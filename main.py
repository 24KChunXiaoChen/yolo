
import os
import sys
import json
import logging
import threading
import time
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog, colorchooser

from PIL import Image, ImageDraw, ImageFont, ImageTk
from loguru import logger



class YOLOInference:
    """
    YOLO模型推理类，支持YOLO pt格式模型
    
    功能：
    - 加载YOLO pt模型
    - 图像推理（内置预处理和后处理）
    - 结果转换为项目标注格式
    """
    
    def __init__(self, model_path: str = None, conf_threshold: float = 0.5, 
                 nms_threshold: float = 0.4, input_size: int = 640):
        """
        初始化YOLO推理类
        
        Args:
            model_path: YOLO pt模型文件路径
            conf_threshold: 置信度阈值（默认0.5）
            nms_threshold: NMS阈值（默认0.4）
            input_size: 输入图像尺寸（默认640） 
        """
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.model = None
        
        # 初始化类别名称映射
        self.class_names = {
            0: 'fire',
            1: 'smoke'
        }
        
        # 设置日志
        self.logger = logging.getLogger(__name__)
        
        # 检查依赖
        try:
            from ultralytics import YOLO
            import torch
            self.YOLO = YOLO
            self.torch = torch
        except ImportError:
            self.YOLO = None
            self.torch = None
            self.logger.error("缺少必要依赖：ultralytics 或 torch。请安装：pip install ultralytics torch")
            return
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def load_model(self, model_path: str) -> bool:
        """
        加载YOLO pt模型
        
        Args:
            model_path: 模型文件路径
            
        Returns:
            bool: 加载是否成功
        """
        try:
            if not os.path.exists(model_path):
                self.logger.error(f"模型文件不存在: {model_path}")
                return False
            
            # 检查文件扩展名
            if not model_path.lower().endswith('.pt'):
                self.logger.error(f"不支持的模型格式，请使用.pt文件: {model_path}")
                return False
            
            # 加载YOLO模型
            self.model = self.YOLO(model_path)
            
            # 获取模型信息
            if hasattr(self.model, 'names'):
                self.class_names = self.model.names
                self.logger.info(f"模型类别: {self.class_names}")
            
            self.logger.info(f"模型加载成功: {model_path}")
            self.model_path = model_path
            return True
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {str(e)}")
            return False
    
    def predict(self, image, project_classes: List[str] = None, class_mapping: Dict[int, int] = None) -> List[Dict[str, Any]]:
        """
        对图像进行预测，只返回项目类别管理中存在的类别
        
        Args:
            image: 输入图像 (BGR格式)
            project_classes: 项目类别名称列表，用于过滤结果
            class_mapping: 模型类别ID到项目类别ID的映射字典 {model_class_id: project_class_id}
            
        Returns:
            List[Dict[str, Any]]: 标注结果列表
        """
        if self.model is None:
            self.logger.error("模型未加载")
            return []
        
        try:
            # 使用YOLO模型进行推理
            results = self.model(
                image,
                conf=self.conf_threshold,
                iou=self.nms_threshold,
                imgsz=self.input_size,
                verbose=False
            )
            
            # 处理检测结果
            detections = []
            if results and len(results) > 0:
                result = results[0]  # 取第一个结果
                
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes
                    
                    # 获取边界框坐标 (xyxy格式)
                    if hasattr(boxes, 'xyxy') and boxes.xyxy is not None:
                        xyxy = boxes.xyxy.cpu().numpy()
                        
                        # 获取置信度
                        confidences = boxes.conf.cpu().numpy() if hasattr(boxes, 'conf') else []
                        
                        # 获取类别ID
                        class_ids = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes, 'cls') else []
                        
                        # 处理每个检测结果
                        for i in range(len(xyxy)):
                            bbox = xyxy[i]  # [x1, y1, x2, y2]
                            confidence = confidences[i] if i < len(confidences) else 0.0
                            model_class_id = class_ids[i] if i < len(class_ids) else 0
                            
                            # 应用类别映射（如果提供）
                            if class_mapping is not None:
                                if model_class_id not in class_mapping:
                                    self.logger.debug(f"跳过未映射的模型类别ID: {model_class_id}")
                                    continue  # 跳过未映射的类别
                                project_class_id = class_mapping[model_class_id]
                            else:
                                # 如果没有映射，直接使用模型类别ID
                                project_class_id = model_class_id
                            
                            # 验证项目类别是否存在
                            if project_classes is not None:
                                if project_class_id >= len(project_classes):
                                    self.logger.debug(f"跳过超出范围的项目类别ID: {project_class_id}")
                                    continue  # 跳过超出范围的类别
                                class_name = project_classes[project_class_id]
                            else:
                                # 如果没有提供项目类别，使用模型类别名称
                                class_name = self.class_names.get(model_class_id, f"class_{model_class_id}")
                            
                            # 创建结果字典
                            detection = {
                                'bbox': [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],  # [x1, y1, x2, y2]
                                'confidence': float(confidence),
                                'class_id': int(project_class_id),
                                'class_name': class_name
                            }
                            
                            detections.append(detection)
            
            self.logger.info(f"检测到 {len(detections)} 个对象（仅包含项目类别）")
            return detections
            
        except Exception as e:
            self.logger.error(f"推理失败: {str(e)}")
            return []
    
    def update_settings(self, conf_threshold: float = None, nms_threshold: float = None):
        """
        更新推理设置
        
        Args:
            conf_threshold: 新的置信度阈值
            nms_threshold: 新的NMS阈值
        """
        if conf_threshold is not None:
            self.conf_threshold = conf_threshold
            self.logger.info(f"置信度阈值更新为: {conf_threshold}")
        
        if nms_threshold is not None:
            self.nms_threshold = nms_threshold
            self.logger.info(f"NMS阈值更新为: {nms_threshold}")
    
    def is_model_loaded(self) -> bool:
        """
        检查模型是否已加载
        
        Returns:
            bool: 模型是否已加载
        """
        return self.model is not None
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            Dict: 模型信息字典
        """
        if not self.is_model_loaded():
            return {}
        
        return {
            'model_path': self.model_path,
            'input_size': self.input_size,
            'conf_threshold': self.conf_threshold,
            'nms_threshold': self.nms_threshold,
            'class_names': self.class_names
        }

class BoundingBox:
    """边界框类 - 用于表示标注的矩形框"""
    
    def __init__(self, x: int, y: int, width: int, height: int):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    
    def to_dict(self) -> Dict[str, int]:
        """转换为字典格式"""
        return {
            'x': self.x,
            'y': self.y,
            'width': self.width,
            'height': self.height
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> 'BoundingBox':
        """从字典创建边界框"""
        return cls(data['x'], data['y'], data['width'], data['height'])
    
    def to_yolo_format(self, image_width: int, image_height: int) -> tuple:
        """转换为YOLO格式 (center_x, center_y, width, height)"""
        center_x = (self.x + self.width / 2) / image_width
        center_y = (self.y + self.height / 2) / image_height
        norm_width = self.width / image_width
        norm_height = self.height / image_height
        return (center_x, center_y, norm_width, norm_height)
    
    @classmethod
    def from_yolo_format(cls, center_x: float, center_y: float, 
                        width: float, height: float, 
                        image_width: int, image_height: int) -> 'BoundingBox':
        """从YOLO格式创建"""
        # 使用四舍五入而不是截断，保持精度
        x = round((center_x - width / 2) * image_width)
        y = round((center_y - height / 2) * image_height)
        w = round(width * image_width)
        h = round(height * image_height)
        return cls(x, y, w, h)

class Annotation:
    """标注类 - 表示单个标注对象"""
    
    def __init__(self, bbox: BoundingBox, class_id: int, 
                 confidence: float = 1.0, annotation_id: Optional[int] = None):
        self.bbox = bbox
        self.class_id = class_id
        self.confidence = confidence
        self.annotation_id = annotation_id
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'bbox': self.bbox.to_dict(),
            'class_id': self.class_id,
            'confidence': self.confidence,
            'annotation_id': self.annotation_id
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Annotation':
        """从字典创建标注"""
        bbox = BoundingBox.from_dict(data['bbox'])
        return cls(
            bbox=bbox,
            class_id=data['class_id'],
            confidence=data.get('confidence', 1.0),
            annotation_id=data.get('annotation_id')
        )

class ImageAnnotation:
    """图像标注 管理单张图片的所有标注"""
    
    def __init__(self, image_path: str, image_width: int, image_height: int):
        self.image_path = image_path
        self.image_width = image_width
        self.image_height = image_height
        self.annotations: List[Annotation] = []
        self._next_id = 0
    
    def add_annotation(self, bbox: BoundingBox, class_id: int, 
                      confidence: float = 1.0) -> int:
        """添加标注"""
        annotation = Annotation(bbox, class_id, confidence, self._next_id)
        self.annotations.append(annotation)
        self._next_id += 1
        return annotation.annotation_id
    
    def remove_annotation(self, annotation_id: int) -> bool:
        """删除标注"""
        for i, ann in enumerate(self.annotations):
            if ann.annotation_id == annotation_id:
                del self.annotations[i]
                return True
        return False
    
    def clear_annotations(self):
        """清空所有标注"""
        self.annotations.clear()
        self._next_id = 0
    
    def get_annotation(self, annotation_id: int) -> Optional[Annotation]:
        """获取指定标注"""
        for ann in self.annotations:
            if ann.annotation_id == annotation_id:
                return ann
        return None
    
    def update_annotation(self, annotation_id: int, bbox: BoundingBox, 
                         class_id: int = None) -> bool:
        """更新标注"""
        annotation = self.get_annotation(annotation_id)
        if annotation:
            annotation.bbox = bbox
            if class_id is not None:
                annotation.class_id = class_id
            return True
        return False
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'image_path': self.image_path,
            'image_width': self.image_width,
            'image_height': self.image_height,
            'annotations': [ann.to_dict() for ann in self.annotations]
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ImageAnnotation':
        """从字典创建图像标注"""    
        img_ann = cls(
            image_path=data['image_path'],
            image_width=data['image_width'],
            image_height=data['image_height']
        )
        
        for ann_data in data.get('annotations', []):
            annotation = Annotation.from_dict(ann_data)
            img_ann.annotations.append(annotation)
            if annotation.annotation_id is not None:
                img_ann._next_id = max(img_ann._next_id, annotation.annotation_id + 1)
        
        return img_ann
    
    def to_yolo_format(self) -> List[str]:
        """转换为YOLO格式字符串列表"""
        yolo_lines = []
        for ann in self.annotations:
            center_x, center_y, width, height = ann.bbox.to_yolo_format(
                self.image_width, self.image_height
            )
            line = f"{ann.class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"
            yolo_lines.append(line)
        return yolo_lines

class AnnotationProject:
    """标注项目 管理整个标注项目"""
    
    def __init__(self, project_name: str, project_path: str, description: str = ""):
        self.project_name = project_name
        self.project_path = project_path
        self.description = description
        # 项目类别：项目实际需要的标注类别，用于手动和自动标注
        self.project_classes: Dict[int, Dict[str, str]] = {}  # class_id -> {'name': str, 'color': str}
        # 保持向后兼容�?
        self.classes = self.project_classes
        self.image_annotations: Dict[str, ImageAnnotation] = {}  # image_path -> ImageAnnotation
        self.current_image_path: Optional[str] = None
        
        # 项目统计信息
        self.total_images = 0
        self.annotated_images = 0
        self.total_annotations = 0
        self.created_at = datetime.now().isoformat()
        self.updated_at = datetime.now().isoformat()
    
    def add_project_class(self, class_name: str, color: str = "#FF0000") -> int:
        """添加项目类别（用于标注的类别）"""
        class_id = len(self.project_classes)
        self.project_classes[class_id] = {'name': class_name, 'color': color}
        return class_id
    
    def add_class(self, class_name: str, color: str = "#FF0000") -> int:
        """添加类别（向后兼容方法）"""
        return self.add_project_class(class_name, color)
    
    def remove_project_class(self, class_id: int) -> bool:
        """删除项目类别"""
        if class_id in self.project_classes:
            del self.project_classes[class_id]
            # 重新分配类别ID
            self._reassign_class_ids()
            return True
        return False
    
    def remove_class(self, class_id: int) -> bool:
        """删除类别（向后兼容方法）"""
        return self.remove_project_class(class_id)
    
    # 新增：按给定顺序重排项目类别，并更新ID到所有标注
    def reorder_project_classes(self, new_order: List[int]) -> bool:
        try:
            current_ids = list(self.project_classes.keys())
            if set(new_order) != set(current_ids) or len(new_order) != len(current_ids):
                return False
            ordered: Dict[int, Dict[str, str]] = {}
            for old_id in new_order:
                ordered[old_id] = self.project_classes[old_id]
            self.project_classes = ordered
            self._reassign_class_ids()
            self.updated_at = datetime.now().isoformat()
            return True
        except Exception as e:
            logger.error(f"类别重排失败: {e}")
            return False
    
    # 新增：更新项目类别颜色
    def update_project_class_color(self, class_id: int, color: str) -> bool:
        if class_id in self.project_classes:
            self.project_classes[class_id]['color'] = color
            self.updated_at = datetime.now().isoformat()
            return True
        return False
    
    def _reassign_class_ids(self):
        """重新分配项目类别ID"""
        old_classes = dict(self.project_classes)
        self.project_classes.clear()
        
        # 创建ID映射
        id_mapping = {}
        for new_id, (old_id, class_info) in enumerate(old_classes.items()):
            self.project_classes[new_id] = class_info
            id_mapping[old_id] = new_id
        
        # 更新所有标注的类别ID
        for img_ann in self.image_annotations.values():
            for ann in img_ann.annotations:
                if ann.class_id in id_mapping:
                    ann.class_id = id_mapping[ann.class_id]
    
    def get_class_name(self, class_id: int) -> Optional[str]:
        """获取类别名称"""
        class_info = self.classes.get(class_id)
        return class_info['name'] if class_info else None
    
    def get_class_color(self, class_id: int) -> Optional[str]:
        """获取类别颜色"""
        class_info = self.classes.get(class_id)
        return class_info['color'] if class_info else None
    
    def get_class_info(self, class_id: int) -> Optional[Dict[str, str]]:
        """获取类别完整信息"""
        return self.classes.get(class_id)
    
    def add_image(self, image_path: str, image_width: int, image_height: int):
        """添加图片"""
        if image_path not in self.image_annotations:
            self.image_annotations[image_path] = ImageAnnotation(
                image_path, image_width, image_height
            )
    
    def get_image_annotation(self, image_path: str) -> Optional[ImageAnnotation]:
        """获取图片标注"""
        return self.image_annotations.get(image_path)
    
    def set_current_image(self, image_path: str):
        """设置当前图片"""
        if image_path in self.image_annotations:
            self.current_image_path = image_path
    
    def get_current_image_annotation(self) -> Optional[ImageAnnotation]:
        """获取当前图片标注"""
        if self.current_image_path:
            return self.image_annotations.get(self.current_image_path)
        return None
    
    def remove_image(self, image_path: str) -> bool:
        """删除图片及其标注数据"""
        if image_path in self.image_annotations:
            del self.image_annotations[image_path]
            # 如果删除的是当前图片，清空当前图片路�?
            if self.current_image_path == image_path:
                self.current_image_path = None
            return True
        return False
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'project_name': self.project_name,
            'project_path': self.project_path,
            'description': self.description,
            'classes': self.project_classes,
            'image_annotations': {
                path: img_ann.to_dict() 
                for path, img_ann in self.image_annotations.items()
            },
            'images': list(self.image_annotations.keys()),  # 添加图片列表
            'current_image_path': self.current_image_path,
            'total_images': self.total_images,
            'annotated_images': self.annotated_images,
            'total_annotations': self.total_annotations,
            'created_at': self.created_at,
            'updated_at': self.updated_at
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AnnotationProject':
        """从字典创建标注项目"""
        project = cls(
            project_name=data['project_name'],
            project_path=data['project_path'],
            description=data.get('description', '')
        )
        
        # 兼容旧格式和新格式的类别数据
        classes_data = data.get('classes', {})
        project.project_classes.clear()
        for k, v in classes_data.items():
            class_id = int(k)
            if isinstance(v, str):  # 旧格式：只有类别名称
                project.project_classes[class_id] = {'name': v, 'color': '#FF0000'}
            else:  # 新格式：包含名称和颜色
                project.project_classes[class_id] = v
        # 保持向后兼容别名
        project.classes = project.project_classes
        
        for path, img_data in data.get('image_annotations', {}).items():
            project.image_annotations[path] = ImageAnnotation.from_dict(img_data)
        
        project.current_image_path = data.get('current_image_path')
        project.total_images = data.get('total_images', 0)
        project.annotated_images = data.get('annotated_images', 0)
        project.total_annotations = data.get('total_annotations', 0)
        project.created_at = data.get('created_at', datetime.now().isoformat())
        project.updated_at = data.get('updated_at', datetime.now().isoformat())
        
        return project
    
    def save_to_file(self, file_path: str):
        """保存到文件"""
        try:
            # 确保文件路径是一个文件而不是目录
            file_path = Path(file_path)
            
            # 如果传入的是目录，则在目录下创建project.json文件
            if file_path.is_dir():
                file_path = file_path / "project.json"
            
            # 确保父目录存在
            file_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 保存数据
            data = self.to_dict()
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            logger.error(f"保存项目文件失败: {e}")
            raise
    
    @classmethod
    def load_from_file(cls, file_path: str) -> 'AnnotationProject':
        """从文件加载标注项目"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    def export_yolo_format(self, output_dir: str):
        """导出YOLO格式"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 保存类别文件
        classes_file = output_path / 'classes.txt'
        with open(classes_file, 'w', encoding='utf-8') as f:
            for class_id in sorted(self.project_classes.keys()):
                f.write(f"{self.project_classes[class_id]['name']}\n")
        
        # 保存标注文件
        labels_dir = output_path / 'labels'
        labels_dir.mkdir(exist_ok=True)
        
        for img_path, img_ann in self.image_annotations.items():
            # 获取图片文件名（不含扩展名）
            img_name = Path(img_path).stem
            label_file = labels_dir / f"{img_name}.txt"
            
            yolo_lines = img_ann.to_yolo_format()
            with open(label_file, 'w') as f:
                f.write('\n'.join(yolo_lines))

class ConfigManager:
    """配置管理器类"""
    
    def __init__(self, config_dir: Optional[str] = None):
        """初始化配置管理器"""
        if config_dir is None:
            # 使用项目根目录下的config.json文件
            project_root = Path(__file__).parent
            self.config_file = project_root / "config.json"
        else:
            self.config_file = Path(config_dir) / "config.json"
            
        self.config_data = {}
        
        self._load_config()
        
    def _load_config(self):
        """加载配置文件"""
        try:
            if self.config_file.exists():
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    self.config_data = json.load(f)
            else:
                self._create_default_config()
        except Exception as e:
            logger.error(f"加载配置文件失败：{e}")
            self._create_default_config()
            
    def _create_default_config(self):
        """创建默认配置"""
        self.config_data = {
            "ui_settings": {
                "window_width": 1400,
                "window_height": 900,
                "theme": "default",
                "language": "zh_CN",
                "auto_save_interval": 300,
                "recent_projects_limit": 10
            },
            "shortcuts": {
                "next_image": "Right",
                "prev_image": "Left",
                "save_annotation": "Control-s",
                "delete_annotation": "Delete",
                "zoom_in": "Control-plus",
                "zoom_out": "Control-minus",
                "fit_to_window": "Control-0",
                "actual_size": "Control-1",
                "new_project": "Control-n",
                "open_project": "Control-o",
                "export_annotations": "Control-e"
            },
            "annotation_settings": {
                "default_line_width": 2,
                "show_confidence": True,
                "show_class_names": True,
                "auto_next_image": False,
                "confirm_delete": True
            },
            "ai_settings": {
                "onnx_model_path": "models/yolo11n.onnx",
                "confidence_threshold": 0.5,
                "nms_threshold": 0.4,
                "input_size": [640, 640],
                "llm_api_url": "https://api.openai.com/v1/chat/completions",
                "llm_api_key": "",
                "llm_model": "gpt-4-vision-preview",
                "llm_max_tokens": 1000,
                "llm_temperature": 0.1
            },
            "yolo_settings": {
                "model_path": "",
                "conf_threshold": 0.7,
                "nms_threshold": 0.4,
                "auto_save": True,
                "show_confidence": True
            },
            "export_settings": {
                "default_format": "yolo",
                "include_images": False,
                "create_backup": True,
                "validate_annotations": True
            },
            "logging": {
                "level": "INFO",
                "max_file_size": "10MB",
                "backup_count": 5,
                "log_to_console": True,
                "log_to_file": True
            },
            "models": {
                "yolo_default": {
                    "name": "YOLO默认模型",
                    "path": "test.pt",
                    "model_classes": [
                        {"id": 0, "name": "fire", "color": "#FF0000"},
                        {"id": 1, "name": "smoke", "color": "#808080"}
                    ],
                    "description": "默认的YOLO模型，支持火灾和烟雾检测"
                }
            }
        }
        
    def save_config(self):
        """保存配置到文件"""
        try:
            config_dir = self.config_file.parent
            config_dir.mkdir(parents=True, exist_ok=True)
            
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"保存配置失败: {e}")
            
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值，支持点号分隔的嵌套键"""
        keys = key.split('.')
        value = self.config_data
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
            
    def set(self, key: str, value: Any):
        """设置配置值，支持点号分隔的嵌套键"""
        keys = key.split('.')
        data = self.config_data
        
        # 导航到最后一级的父级
        for k in keys[:-1]:
            if k not in data:
                data[k] = {}
            data = data[k]
            
        # 设置最后一级的值
        data[keys[-1]] = value
        
    def get_ui_settings(self) -> Dict[str, Any]:
        """获取UI设置"""
        return self.get('app_settings.ui_settings', {})
        
    def get_shortcuts(self) -> Dict[str, str]:
        """获取快捷键设置"""
        return self.get('app_settings.shortcuts', {})
        
    def get_annotation_settings(self) -> Dict[str, Any]:
        """获取标注设置"""
        return self.get('app_settings.annotation_settings', {})
        
    def get_ai_settings(self) -> Dict[str, Any]:
        """获取AI设置"""
        return self.get('app_settings.ai_settings', {})
        
    def get_export_settings(self) -> Dict[str, Any]:
        """获取导出设置"""
        return self.get('app_settings.export_settings', {})
        
    def get_logging_settings(self) -> Dict[str, Any]:
        """获取日志设置"""
        return self.get('app_settings.logging', {})
        
    def get_yolo_settings(self) -> Dict[str, Any]:
        """获取YOLO设置"""
        return self.get('app_settings.yolo_settings', {})
        
    def update_ui_settings(self, settings: Dict[str, Any]):
        """更新UI设置"""
        if 'app_settings' not in self.config_data:
            self.config_data['app_settings'] = {}
        self.config_data['app_settings']['ui_settings'] = settings
        
    def update_shortcuts(self, shortcuts: Dict[str, str]):
        """更新快捷键设置"""
        if 'app_settings' not in self.config_data:
            self.config_data['app_settings'] = {}
        self.config_data['app_settings']['shortcuts'] = shortcuts
        
    def update_annotation_settings(self, settings: Dict[str, Any]):
        """更新标注设置"""
        if 'app_settings' not in self.config_data:
            self.config_data['app_settings'] = {}
        self.config_data['app_settings']['annotation_settings'] = settings
        
    def update_ai_settings(self, settings: Dict[str, Any]):
        """更新AI设置"""
        if 'app_settings' not in self.config_data:
            self.config_data['app_settings'] = {}
        self.config_data['app_settings']['ai_settings'] = settings
        
    def update_yolo_settings(self, settings: Dict[str, Any]):
        """更新YOLO设置"""
        if 'app_settings' not in self.config_data:
            self.config_data['app_settings'] = {}
        self.config_data['app_settings']['yolo_settings'] = settings
        
    def add_recent_project(self, project_path: str):
        """添加最近项目项"""
        recent_projects = self.get('app_settings.recent_projects', [])
        
        # 如果项目已存在，先移除旧项
        if project_path in recent_projects:
            recent_projects.remove(project_path)
            
        # 添加到列表开头
        recent_projects.insert(0, project_path)
        
        # 限制列表长度
        limit = self.get('app_settings.ui_settings.recent_projects_limit', 10)
        recent_projects = recent_projects[:limit]
        
        # 保存回配置文件
        if 'app_settings' not in self.config_data:
            self.config_data['app_settings'] = {}
        self.config_data['app_settings']['recent_projects'] = recent_projects
        
    def get_recent_projects(self) -> list:
        """获取最近项目列表"""
        return self.get('app_settings.recent_projects', [])
        
    def remove_recent_project(self, project_path: str):
        """移除最近项目项"""    
        recent_projects = self.get('app_settings.recent_projects', [])
        if project_path in recent_projects:
            recent_projects.remove(project_path)
            if 'app_settings' not in self.config_data:
                self.config_data['app_settings'] = {}
            self.config_data['app_settings']['recent_projects'] = recent_projects
            
    def get_models(self) -> Dict[str, Dict[str, Any]]:
        """获取模型配置"""
        return self.get('models', {})
        
    def save_yolo_settings(self, settings: Dict[str, Any]):
        """保存YOLO设置"""
        self.update_yolo_settings(settings)
        self.save_config()
        
    def reset_to_default(self):
        """重置为默认配置"""
        self._create_default_config()
        self.save_config()
        
    def add_model(self, model_name: str, model_config: Dict[str, Any]) -> bool:
        """添加模型到配置"""
        try:
            model_id = model_name.lower().replace(' ', '_')
            
            # 确保配置包含必要字段
            required_fields = ['name', 'path', 'model_classes']
            for field in required_fields:
                if field not in model_config:
                    return False
            
            # 确保models配置存在
            if 'models' not in self.config_data:
                self.config_data['models'] = {}
                
            self.config_data['models'][model_id] = model_config
            
            # 保存配置
            self.save_config()
            return True
            
        except Exception as e:
            logger.error(f"添加模型配置失败: {e}")
            return False
            
    def update_model(self, model_id: str, model_config: Dict[str, Any]) -> bool:
        """更新模型配置"""
        try:
            # 确保models配置存在
            if 'models' not in self.config_data:
                self.config_data['models'] = {}
                
            self.config_data['models'][model_id] = model_config
            
            # 保存配置
            self.save_config()
            return True
            
        except Exception as e:
            logger.error(f"更新模型配置失败: {e}")
            return False
            
    def delete_model(self, model_id: str) -> bool:
        """删除模型配置"""
        try:
            # 确保models配置存在
            if 'models' not in self.config_data:
                return False
                
            if model_id in self.config_data['models']:
                del self.config_data['models'][model_id]
                
                # 保存配置
                self.save_config()
                return True
            else:
                return False
                
        except Exception as e:
            logger.error(f"删除模型配置失败: {e}")
            return False

class ImageCanvas(tk.Frame):
    """图片画布组件"""
    
    def __init__(self, parent, on_annotation_added=None, on_annotation_selected=None, on_annotation_deleted=None, **kwargs):
        super().__init__(parent, **kwargs)
        
        # 画布相关
        self.canvas = None
        self.scrollbar_v = None
        self.scrollbar_h = None
        
        # 图片相关
        self.original_image = None
        self.display_image = None
        self.image_item = None
        self.image_path = None
        
        # 缩放和平�?
        self.scale_factor = 1.0
        self.min_scale = 0.1
        self.max_scale = 10.0
        self.pan_start_x = 0
        self.pan_start_y = 0
        self.is_panning = False
        
        # 标注相关
        self.annotations = []
        self.annotation_items = []  # 画布上的标注图形对象
        self.current_annotation = None
        self.is_drawing = False
        self.draw_start_x = 0
        self.draw_start_y = 0
        self.selected_annotation_index = -1
        self.annotation_enabled = True  # 标注功能是否启用
        
        # 交互状�?
        self.is_dragging = False
        self.is_resizing = False
        self.drag_start_x = 0
        self.drag_start_y = 0
        self.resize_handle = None  # 'nw', 'ne', 'sw', 'se', 'n', 's', 'e', 'w'
        self.resize_start_bbox = None
        self.handle_size = 8  # 调整大小控制点的大小
        self.handle_items = []  # 控制点图形对�?
        
        # 类别信息
        self.classes = []
        self.current_class_id = 0
        
        # 回调函数
        self.on_annotation_added = on_annotation_added
        self.on_annotation_selected = on_annotation_selected
        self.on_annotation_deleted = on_annotation_deleted
        self.on_annotation_modified = None
        
        # 显示设置
        self.show_class_names = True
        self.show_confidence = True
        self.line_width = 2
        
        self._setup_ui()
        self._bind_events()
        
    def _setup_ui(self):
        """设置UI界面"""
        # 创建画布和滚动条
        self.canvas = tk.Canvas(
            self, 
            bg='gray90',
            highlightthickness=0,
            cursor='cross'
        )
        
        self.scrollbar_v = ttk.Scrollbar(
            self, 
            orient='vertical', 
            command=self.canvas.yview
        )
        self.scrollbar_h = ttk.Scrollbar(
            self, 
            orient='horizontal', 
            command=self.canvas.xview
        )
        
        self.canvas.configure(
            yscrollcommand=self.scrollbar_v.set,
            xscrollcommand=self.scrollbar_h.set
        )
        
        # 布局
        self.canvas.grid(row=0, column=0, sticky='nsew')
        self.scrollbar_v.grid(row=0, column=1, sticky='ns')
        self.scrollbar_h.grid(row=1, column=0, sticky='ew')
        
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        
    def _bind_events(self):
        """绑定事件"""
        # 鼠标事件 - 使用改进的绑定方式
        def on_canvas_click(event):
            self.canvas.focus_set()
            
        self.canvas.bind('<Button-1>', lambda e: [on_canvas_click(e), self._on_left_click(e)])
        self.canvas.bind('<B1-Motion>', self._on_left_drag)
        self.canvas.bind('<ButtonRelease-1>', self._on_left_release)
        self.canvas.bind('<Button-3>', lambda e: [on_canvas_click(e), self._on_right_click(e)])
        self.canvas.bind('<Motion>', self._on_mouse_move)
        
        # 鼠标滚轮缩放
        self.canvas.bind('<MouseWheel>', self._on_mouse_wheel)
        self.canvas.bind('<Button-4>', self._on_mouse_wheel)  # Linux
        self.canvas.bind('<Button-5>', self._on_mouse_wheel)  # Linux
        
        # 键盘事件
        self.canvas.bind('<Key>', self._on_key_press)
        self.canvas.focus_set()
        
        # 确保画布可以获得焦点
        self.canvas.config(highlightthickness=1)
        
    def load_image(self, image_path) -> bool:
        """加载图片"""
        logger.info(f"开始加载图�? {image_path}")
        try:
            # 支持PIL Image对象或文件路�?
            if isinstance(image_path, str):
                self.image_path = image_path
                logger.info(f"尝试打开图片文件: {image_path}")
                self.original_image = Image.open(image_path)
            else:
                # 假设是PIL Image对象
                self.image_path = "memory_image"
                self.original_image = image_path
                logger.info("使用PIL Image对象")
            
            # 重置缩放
            self.scale_factor = 1.0
            self._update_display_image()
            self._fit_to_window()
            
            logger.info(f"图片加载成功：{image_path}")
            return True
            
        except Exception as e:
            logger.error(f"图片加载失败 {image_path}: {e}")
            logger.info(f"调用show_placeholder显示占位图")
            
            # 清理旧图像数�?
            self.original_image = None
            self.display_image = None
            self.photo_image = None
            
            # 清除画布上的旧图�?
            if self.image_item:
                self.canvas.delete(self.image_item)
                self.image_item = None
            
            # 显示占位�?
            self.show_placeholder(f"无法加载图片\n{image_path}")
            logger.info(f"show_placeholder调用完成")
            
            return False
            
    def _update_display_image(self):
        """更新显示图片"""
        if not self.original_image:
            return
            
        # 计算缩放后的尺寸
        width = int(self.original_image.width * self.scale_factor)
        height = int(self.original_image.height * self.scale_factor)
        
        # 缩放图片
        if self.scale_factor == 1.0:
            self.display_image = self.original_image
        else:
            self.display_image = self.original_image.resize(
                (width, height), 
                Image.Resampling.LANCZOS
            )
            
        # 转换为Tkinter格式
        self.photo_image = ImageTk.PhotoImage(self.display_image)
        
        # 更新画布
        if self.image_item:
            self.canvas.delete(self.image_item)
            
        self.image_item = self.canvas.create_image(
            0, 0, 
            anchor='nw', 
            image=self.photo_image
        )
        
        # 更新滚动区域
        self.canvas.configure(scrollregion=self.canvas.bbox('all'))
        
        # 重绘标注
        self._redraw_annotations()
        
    def _fit_to_window(self):
        """适应窗口大小"""
        if not self.original_image:
            return
            
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            self.after(100, self._fit_to_window)
            return
            
        # 计算适应窗口的缩放比�?
        scale_x = canvas_width / self.original_image.width
        scale_y = canvas_height / self.original_image.height
        self.scale_factor = min(scale_x, scale_y, 1.0)  # 不放�?
        
        self._update_display_image()
        
    def zoom_in(self):
        """放大"""
        new_scale = self.scale_factor * 1.2
        if new_scale <= self.max_scale:
            self.scale_factor = new_scale
            self._update_display_image()
            
    def zoom_out(self):
        """缩小"""
        new_scale = self.scale_factor / 1.2
        if new_scale >= self.min_scale:
            self.scale_factor = new_scale
            self._update_display_image()
            
    def actual_size(self):
        """实际大小"""
        self.scale_factor = 1.0
        self._update_display_image()
        
    def fit_to_window(self):
        """适应窗口"""
        self._fit_to_window()
        
    def _on_left_click(self, event):
        """左键点击事件"""
        if not self.original_image or not self.annotation_enabled:
            return
            
        # 获取画布坐标
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        
        # 检查是否点击了调整大小控制�?
        if self.selected_annotation_index >= 0:
            handle = self._get_resize_handle_at_point(canvas_x, canvas_y)
            if handle:
                self.is_resizing = True
                self.resize_handle = handle
                self.resize_start_bbox = self.annotations[self.selected_annotation_index]['bbox'].copy()
                self.drag_start_x = canvas_x
                self.drag_start_y = canvas_y
                return
        
        # 检查是否点击了现有标注
        clicked_annotation = self._get_annotation_at_point(canvas_x, canvas_y)
        
        if clicked_annotation is not None:
            # 选中标注
            self.selected_annotation_index = clicked_annotation
            self._draw_resize_handles()
            if self.on_annotation_selected:
                self.on_annotation_selected(clicked_annotation)
                
            # 开始拖�?
            self.is_dragging = True
            self.drag_start_x = canvas_x
            self.drag_start_y = canvas_y
        else:
            # 取消选中
            self.selected_annotation_index = -1
            self._clear_resize_handles()
            
            # 检查点击位置是否在图像区域�?
            if not self._is_point_in_image(canvas_x, canvas_y):
                return  # 不允许在图像区域外开始标�?
            
            # 检查是否有选择类别
            if self.current_class_id is None or not self.classes:
                # 显示提示信息
                from tkinter import messagebox
                messagebox.showwarning(
                    "无法标注", 
                    "请先添加类别并选择一个类别后再进行标注"
                )
                return
            
            # 开始绘制新标注
            self.is_drawing = True
            self.draw_start_x = canvas_x
            self.draw_start_y = canvas_y
            
            # 获取当前类别颜色
            current_class_info = self._get_class_info(self.current_class_id)
            current_color = current_class_info.get('color', '#FF0000') if current_class_info else '#FF0000'
            
            # 创建临时矩形
            self.current_annotation = self.canvas.create_rectangle(
                canvas_x, canvas_y, canvas_x, canvas_y,
                outline=current_color, width=self.line_width, fill=''
            )
            
        self._redraw_annotations()
        
    # 其他方法的实现将在后续添�?..
    def _get_annotation_at_point(self, x: float, y: float) -> Optional[int]:
        """获取指定点处的标注索引"""
        for i, annotation in enumerate(self.annotations):
            bbox = annotation['bbox']
            # 转换为画布坐标
            x1 = bbox['x'] * self.scale_factor
            y1 = bbox['y'] * self.scale_factor
            x2 = (bbox['x'] + bbox['width']) * self.scale_factor
            y2 = (bbox['y'] + bbox['height']) * self.scale_factor
            
            if x1 <= x <= x2 and y1 <= y <= y2:
                return i
        return None
        
    def _is_point_in_image(self, canvas_x: float, canvas_y: float) -> bool:
        """检查点是否在图像区域内"""
        if not self.original_image:
            return False
        image_width = self.original_image.width * self.scale_factor
        image_height = self.original_image.height * self.scale_factor
        return 0 <= canvas_x <= image_width and 0 <= canvas_y <= image_height
        
    # 其他方法的实现将在后续添�?..
    def show_placeholder(self, message="图片加载失败"):
        """显示占位符"""
        # 清除画布
        self.canvas.delete("all")
        
        # 获取画布尺寸
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            # 画布尚未初始化，延迟执行
            self.after(100, lambda: self.show_placeholder(message))
            return
        
        # 绘制占位�?
        center_x = canvas_width // 2
        center_y = canvas_height // 2
        
        # 绘制背景矩形
        self.canvas.create_rectangle(
            0, 0, canvas_width, canvas_height,
            fill='lightgray', outline='gray'
        )
        
        # 绘制文本
        self.canvas.create_text(
            center_x, center_y,
            text=message,
            font=('Arial', 14),
            fill='darkgray',
            justify='center'
        )
        
    # 添加其他必要的方�?..
    def _redraw_annotations(self):
        """重绘所有标注"""
        # 清除现有标注图形
        for item in self.annotation_items:
            self.canvas.delete(item)
        self.annotation_items.clear()
        
        # 重绘所有标注
        for i, annotation in enumerate(self.annotations):
            self._draw_annotation(annotation, i)
            
        # 重绘选中标注的控制点
        if self.selected_annotation_index >= 0:
            self._draw_resize_handles()
            
    def _draw_annotation(self, annotation: Dict, index: int):
        """绘制单个标注"""
        bbox = annotation['bbox']
        class_id = annotation.get('class_id', 0)
        confidence = annotation.get('confidence', 1.0)
        
        # 转换为画布坐�?
        x1 = bbox['x'] * self.scale_factor
        y1 = bbox['y'] * self.scale_factor
        x2 = (bbox['x'] + bbox['width']) * self.scale_factor
        y2 = (bbox['y'] + bbox['height']) * self.scale_factor
        
        # 获取类别信息
        class_info = self._get_class_info(class_id)
        color = class_info.get('color', '#FF0000') if class_info else '#FF0000'
        class_name = class_info.get('name', f'class_{class_id}') if class_info else f'class_{class_id}'
        
        # 绘制矩形
        rect_item = self.canvas.create_rectangle(
            x1, y1, x2, y2,
            outline=color,
            width=self.line_width,
            fill=''
        )
        self.annotation_items.append(rect_item)
        
        # 绘制标签
        if self.show_class_names or self.show_confidence:
            label_text = ""
            if self.show_class_names:
                label_text += class_name
            if self.show_confidence:
                if label_text:
                    label_text += f" {confidence:.2f}"
                else:
                    label_text = f"{confidence:.2f}"
                    
            # 创建标签背景
            text_item = self.canvas.create_text(
                x1, y1 - 5,
                text=label_text,
                anchor='sw',
                fill=color,
                font=('Arial', 9, 'bold')
            )
            self.annotation_items.append(text_item)
            
    def _get_class_info(self, class_id: int) -> Optional[Dict]:
        """获取类别信息"""
        for class_info in self.classes:
            if class_info.get('id') == class_id:
                return class_info
        return None
        
    def _draw_resize_handles(self):
        """绘制调整大小控制点"""
        if self.selected_annotation_index < 0 or self.selected_annotation_index >= len(self.annotations):
            return
            
        annotation = self.annotations[self.selected_annotation_index]
        bbox = annotation['bbox']
        
        # 转换为画布坐标
        x1 = bbox['x'] * self.scale_factor
        y1 = bbox['y'] * self.scale_factor
        x2 = (bbox['x'] + bbox['width']) * self.scale_factor
        y2 = (bbox['y'] + bbox['height']) * self.scale_factor
        
        # 清除旧的控制�?
        self._clear_resize_handles()
        
        # 控制点位�?
        handles = {
            'nw': (x1, y1), 'ne': (x2, y1),
            'sw': (x1, y2), 'se': (x2, y2),
            'n': ((x1 + x2) / 2, y1), 's': ((x1 + x2) / 2, y2),
            'w': (x1, (y1 + y2) / 2), 'e': (x2, (y1 + y2) / 2)
        }
        
        # 绘制控制�?
        for handle, (x, y) in handles.items():
            handle_item = self.canvas.create_rectangle(
                x - self.handle_size // 2, y - self.handle_size // 2,
                x + self.handle_size // 2, y + self.handle_size // 2,
                fill='white', outline='blue', width=1
            )
            self.handle_items.append(handle_item)
            
    def _clear_resize_handles(self):
        """清除调整大小控制点"""
        for item in self.handle_items:
            self.canvas.delete(item)
        self.handle_items.clear()
        
    def _get_resize_handle_at_point(self, x: float, y: float) -> Optional[str]:
        """获取指定点处的调整大小控制点"""
        if self.selected_annotation_index < 0:
            return None
            
        annotation = self.annotations[self.selected_annotation_index]
        bbox = annotation['bbox']
        
        # 转换为画布坐�?
        x1 = bbox['x'] * self.scale_factor
        y1 = bbox['y'] * self.scale_factor
        x2 = (bbox['x'] + bbox['width']) * self.scale_factor
        y2 = (bbox['y'] + bbox['height']) * self.scale_factor
        
        # 控制点位置和检测区�?
        handles = {
            'nw': (x1, y1), 'ne': (x2, y1),
            'sw': (x1, y2), 'se': (x2, y2),
            'n': ((x1 + x2) / 2, y1), 's': ((x1 + x2) / 2, y2),
            'w': (x1, (y1 + y2) / 2), 'e': (x2, (y1 + y2) / 2)
        }
        
        # 检查点击是否在控制点范围内
        for handle, (hx, hy) in handles.items():
            if abs(x - hx) <= self.handle_size and abs(y - hy) <= self.handle_size:
                return handle
        return None
        
    # 添加其他必要的方�?..
    def set_classes(self, classes: List[Dict]):
        """设置类别列表"""
        self.classes = classes
        
    def set_current_class(self, class_id):
        """设置当前类别"""
        self.current_class_id = class_id
        
    def set_annotations(self, annotations: List[Dict]):
        """设置标注列表"""
        self.annotations = annotations
        self._redraw_annotations()
        
    def get_annotations(self) -> List[Dict]:
        """获取标注列表"""
        return self.annotations
        
    def clear_annotations(self):
        """清除所有标注"""
        self.annotations.clear()
        self._redraw_annotations()
        
    def clear_image(self):
        """清除图像"""
        self.original_image = None
        self.display_image = None
        self.image_path = None
        if self.image_item:
            self.canvas.delete(self.image_item)
            self.image_item = None
        self.clear_annotations()
        
    def set_annotation_enabled(self, enabled: bool):
        """设置标注功能是否启用"""
        self.annotation_enabled = enabled
        if enabled:
            self.canvas.configure(cursor='cross')
        else:
            self.canvas.configure(cursor='arrow')
            
    def set_display_settings(self, show_class_names: bool = True, 
                           show_confidence: bool = True, line_width: int = 2):
        """设置显示设置"""
        self.show_class_names = show_class_names
        self.show_confidence = show_confidence
        self.line_width = line_width
        self._redraw_annotations()
        
    # 添加其他事件处理方法的简化实�?..
    def _on_left_drag(self, event):
        """左键拖拽事件"""
        if not self.original_image or not self.annotation_enabled:
            return
            
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        
        if self.is_resizing and self.resize_handle:
            # 调整标注大小
            self._handle_resize_drag(canvas_x, canvas_y)
        elif self.is_dragging and self.selected_annotation_index >= 0:
            # 拖动标注
            self._handle_annotation_drag(canvas_x, canvas_y)
        elif self.is_drawing and self.current_annotation:
            # 绘制新标注
            self.canvas.coords(
                self.current_annotation,
                self.draw_start_x, self.draw_start_y,
                canvas_x, canvas_y
            )
            
    def _on_left_release(self, event):
        """左键释放事件"""
        if not self.original_image or not self.annotation_enabled:
            return
            
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        
        if self.is_resizing:
            # 完成调整大小
            self.is_resizing = False
            self.resize_handle = None
            self.resize_start_bbox = None
            
        elif self.is_dragging:
            # 完成拖动
            self.is_dragging = False
            
        elif self.is_drawing and self.current_annotation:
            # 完成绘制新标注
            self._finish_drawing_annotation(canvas_x, canvas_y)
            
    def _on_right_click(self, event):
        """右键点击事件"""
        if not self.original_image or not self.annotation_enabled:
            return
            
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        
        # 检查是否点击了标注
        clicked_annotation = self._get_annotation_at_point(canvas_x, canvas_y)
        
        if clicked_annotation is not None:
            # 显示右键菜单
            self._show_context_menu(event, clicked_annotation)
            
    def _on_mouse_move(self, event):
        """鼠标移动事件"""
        if not self.original_image:
            return
            
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        
        # 更新鼠标光标
        if self.selected_annotation_index >= 0:
            handle = self._get_resize_handle_at_point(canvas_x, canvas_y)
            if handle:
                self._set_resize_cursor(handle)
            else:
                annotation = self._get_annotation_at_point(canvas_x, canvas_y)
                if annotation is not None:
                    self.canvas.configure(cursor='hand2')
                else:
                    self.canvas.configure(cursor='cross')
        else:
            annotation = self._get_annotation_at_point(canvas_x, canvas_y)
            if annotation is not None:
                self.canvas.configure(cursor='hand2')
            else:
                self.canvas.configure(cursor='cross')
                
    def _handle_resize_drag(self, canvas_x: float, canvas_y: float):
        """处理调整大小拖拽"""
        if self.selected_annotation_index < 0 or not self.resize_start_bbox:
            return
            
        # 计算新的边界框
        new_bbox = self._calculate_resized_bbox(
            self.resize_start_bbox, self.resize_handle, 
            canvas_x, canvas_y, self.drag_start_x, self.drag_start_y
        )
        
        # 更新标注
        if new_bbox:
            # 转换为图像坐标
            image_bbox = {
                'x': int(new_bbox['x'] / self.scale_factor),
                'y': int(new_bbox['y'] / self.scale_factor),
                'width': int(new_bbox['width'] / self.scale_factor),
                'height': int(new_bbox['height'] / self.scale_factor)
            }
            
            self.annotations[self.selected_annotation_index]['bbox'] = image_bbox
            self._redraw_annotations()
            
    def _handle_annotation_drag(self, canvas_x: float, canvas_y: float):
        """处理标注拖拽"""
        if self.selected_annotation_index < 0:
            return
            
        # 计算偏移量
        dx = canvas_x - self.drag_start_x
        dy = canvas_y - self.drag_start_y
        
        # 更新标注位置
        annotation = self.annotations[self.selected_annotation_index]
        bbox = annotation['bbox']
        
        # 转换为图像坐标的偏移
        image_dx = int(dx / self.scale_factor)
        image_dy = int(dy / self.scale_factor)
        
        # 更新边界框
        new_x = max(0, bbox['x'] + image_dx)
        new_y = max(0, bbox['y'] + image_dy)
        
        # 确保不超出图像边界
        if self.original_image:
            new_x = min(new_x, self.original_image.width - bbox['width'])
            new_y = min(new_y, self.original_image.height - bbox['height'])
        
        bbox['x'] = new_x
        bbox['y'] = new_y
        
        # 更新拖拽起始点
        self.drag_start_x = canvas_x
        self.drag_start_y = canvas_y
        
        self._redraw_annotations()
        
    def _finish_drawing_annotation(self, canvas_x: float, canvas_y: float):
        """完成绘制新标注"""
        if not self.current_annotation:
            return
            
        # 计算边界框
        x1 = min(self.draw_start_x, canvas_x)
        y1 = min(self.draw_start_y, canvas_y)
        x2 = max(self.draw_start_x, canvas_x)
        y2 = max(self.draw_start_y, canvas_y)
        
        width = x2 - x1
        height = y2 - y1
        
        # 检查最小尺寸
        if width < 10 or height < 10:
            self.canvas.delete(self.current_annotation)
            self.current_annotation = None
            self.is_drawing = False
            return
            
        # 转换为图像坐标
        image_x = int(x1 / self.scale_factor)
        image_y = int(y1 / self.scale_factor)
        image_width = int(width / self.scale_factor)
        image_height = int(height / self.scale_factor)
        
        # 创建新标注
        new_annotation = {
            'bbox': {
                'x': image_x,
                'y': image_y,
                'width': image_width,
                'height': image_height
            },
            'class_id': self.current_class_id,
            'confidence': 1.0,
            'annotation_id': len(self.annotations)
        }
        
        self.annotations.append(new_annotation)
        
        # 清理临时绘制
        self.canvas.delete(self.current_annotation)
        self.current_annotation = None
        self.is_drawing = False
        
        # 重绘标注
        self._redraw_annotations()
        
        # 触发回调
        if self.on_annotation_added:
            self.on_annotation_added(new_annotation)
            
    def _show_context_menu(self, event, annotation_index: int):
        """显示右键菜单"""
        context_menu = tk.Menu(self, tearoff=0)
        context_menu.add_command(
            label="删除标注",
            command=lambda: self._delete_annotation(annotation_index)
        )
        
        try:
            context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            context_menu.grab_release()
            
    def _delete_annotation(self, annotation_index: int):
        """删除指定标注"""
        if 0 <= annotation_index < len(self.annotations):
            del self.annotations[annotation_index]
            self.selected_annotation_index = -1
            self._clear_resize_handles()
            self._redraw_annotations()
            
            if self.on_annotation_deleted:
                self.on_annotation_deleted(annotation_index)
                
    def _set_resize_cursor(self, handle: str):
        """设置调整大小光标"""
        cursor_map = {
            'nw': 'top_left_corner',
            'ne': 'top_right_corner',
            'sw': 'bottom_left_corner',
            'se': 'bottom_right_corner',
            'n': 'top_side',
            's': 'bottom_side',
            'w': 'left_side',
            'e': 'right_side'
        }
        cursor = cursor_map.get(handle, 'arrow')
        self.canvas.configure(cursor=cursor)
        
    def _calculate_resized_bbox(self, original_bbox: dict, handle: str, 
                               current_x: float, current_y: float,
                               start_x: float, start_y: float) -> dict:
        """计算调整大小后的边界框"""
        dx = current_x - start_x
        dy = current_y - start_y
        
        new_bbox = original_bbox.copy()
        
        if 'w' in handle:  # 左边
            new_bbox['x'] += dx
            new_bbox['width'] -= dx
        elif 'e' in handle:  # 右边
            new_bbox['width'] += dx
            
        if 'n' in handle:  # 上边
            new_bbox['y'] += dy
            new_bbox['height'] -= dy
        elif 's' in handle:  # 下边
            new_bbox['height'] += dy
            
        # 确保最小尺寸
        if new_bbox['width'] < 10:
            new_bbox['width'] = 10
        if new_bbox['height'] < 10:
            new_bbox['height'] = 10
            
        return new_bbox
        
    def select_annotation(self, annotation_index: int):
        """选择标注"""
        if 0 <= annotation_index < len(self.annotations):
            self.selected_annotation_index = annotation_index
            self._draw_resize_handles()
            self._redraw_annotations()
            
    def load_annotations(self, annotations: List[Dict]):
        """加载标注列表"""
        self.annotations = annotations
        self.selected_annotation_index = -1
        self._clear_resize_handles()
        self._redraw_annotations()
        
    def _on_mouse_wheel(self, event):
        """鼠标滚轮事件"""
        if not self.original_image:
            return
            
        # 获取滚轮方向
        if event.delta > 0 or event.num == 4:
            self.zoom_in()
        else:
            self.zoom_out()
            
    def _on_key_press(self, event):
        """键盘按键事件"""
        if not self.annotation_enabled:
            return
        if event.keysym == 'Delete' and self.selected_annotation_index >= 0:
            self.delete_selected_annotation()
        
    def delete_selected_annotation(self):
        """删除选中的标注"""
        if self.selected_annotation_index >= 0:
            del self.annotations[self.selected_annotation_index]
            self.selected_annotation_index = -1
            self._clear_resize_handles()
            self._redraw_annotations()

class YOLOSettingsDialog:
    """YOLO设置对话框类"""
    
    def __init__(self, parent, current_settings=None):
        """
        初始化设置对话框
        
        Args:
            parent: 父窗口
            current_settings: 当前设置字典
        """
        self.parent = parent
        self.result = None
        self.dialog = None
        
        # 默认设置
        self.settings = {
            'model_path': '',
            'conf_threshold': 0.5,
            'nms_threshold': 0.4,
            'auto_save': True,
            'show_confidence': True
        }
        
        # 更新当前设置
        if current_settings:
            self.settings.update(current_settings)
        
        self._create_dialog()
    
    def _create_dialog(self):
        """创建对话框界面"""
        self.dialog = tk.Toplevel(self.parent)
        self.dialog.title("YOLO自动标注设置")
        self.dialog.geometry("500x550")
        self.dialog.resizable(True, True)
        self.dialog.minsize(500, 550)
        self.dialog.transient(self.parent)
        self.dialog.grab_set()
        
        # 居中显示
        self.dialog.geometry("+%d+%d" % (
            self.parent.winfo_rootx() + 50,
            self.parent.winfo_rooty() + 50
        ))
        
        # 创建主框�?
        main_frame = ttk.Frame(self.dialog, padding=10)
        main_frame.pack(fill='both', expand=True)
        
        # 模型设置
        self._create_model_section(main_frame)
        
        # 推理参数设置
        self._create_inference_section(main_frame)
        
        # 显示选项
        self._create_display_section(main_frame)
        
        # 按钮区域
        self._create_buttons(main_frame)
        
        # 绑定关闭事件
        self.dialog.protocol("WM_DELETE_WINDOW", self._on_cancel)
    
    def _create_model_section(self, parent):
        """创建模型设置区域"""
        model_frame = ttk.LabelFrame(parent, text="模型设置", padding=10)
        model_frame.pack(fill='x', pady=(0, 10))
        
        # 模型路径
        ttk.Label(model_frame, text="YOLO模型路径(.pt):").pack(anchor='w')
        
        path_frame = ttk.Frame(model_frame)
        path_frame.pack(fill='x', pady=(5, 10))
        
        self.model_path_var = tk.StringVar(value=self.settings['model_path'])
        self.model_path_entry = ttk.Entry(path_frame, textvariable=self.model_path_var)
        self.model_path_entry.pack(side='left', fill='x', expand=True, padx=(0, 5))
        
        ttk.Button(path_frame, text="浏览", command=self._browse_model_file).pack(side='right')
        
        # 添加提示信息
        ttk.Label(
            model_frame,
            text="提示：可以直接输入模型文件路径，或点�?浏览'按钮选择文件",
            foreground='blue',
            font=('TkDefaultFont', 8)
        ).pack(anchor='w', pady=(2, 5))
        
        # 模型信息显示
        self.model_info_var = tk.StringVar(value="未选择模型")
        ttk.Label(
            model_frame,
            textvariable=self.model_info_var,
            foreground='gray'
        ).pack(anchor='w')
        
        # 如果已有模型路径，显示模型信�?
        if self.settings['model_path']:
            self._update_model_info()
    
    def _create_inference_section(self, parent):
        """创建推理参数设置区域"""
        inference_frame = ttk.LabelFrame(parent, text="推理参数", padding=10)
        inference_frame.pack(fill='x', pady=(0, 10))
        
        # 置信度阈值
        ttk.Label(inference_frame, text="置信度阈值:").pack(anchor='w')
        
        conf_frame = ttk.Frame(inference_frame)
        conf_frame.pack(fill='x', pady=(5, 10))
        
        self.conf_threshold_var = tk.DoubleVar(value=self.settings['conf_threshold'])
        self.conf_scale = ttk.Scale(
            conf_frame,
            from_=0.1,
            to=0.9,
            variable=self.conf_threshold_var,
            orient='horizontal',
            command=self._on_conf_changed
        )
        self.conf_scale.pack(side='left', fill='x', expand=True, padx=(0, 10))
        
        self.conf_label = ttk.Label(conf_frame, text=f"{self.settings['conf_threshold']:.2f}")
        self.conf_label.pack(side='right')
        
        # NMS阈值
        ttk.Label(inference_frame, text="NMS阈值:").pack(anchor='w')
        
        nms_frame = ttk.Frame(inference_frame)
        nms_frame.pack(fill='x', pady=(5, 0))
        
        self.nms_threshold_var = tk.DoubleVar(value=self.settings['nms_threshold'])
        self.nms_scale = ttk.Scale(
            nms_frame,
            from_=0.1,
            to=0.9,
            variable=self.nms_threshold_var,
            orient='horizontal',
            command=self._on_nms_changed
        )
        self.nms_scale.pack(side='left', fill='x', expand=True, padx=(0, 10))
        
        self.nms_label = ttk.Label(nms_frame, text=f"{self.settings['nms_threshold']:.2f}")
        self.nms_label.pack(side='right')
    
    def _create_display_section(self, parent):
        """创建显示选项区域"""
        display_frame = ttk.LabelFrame(parent, text="显示选项", padding=10)
        display_frame.pack(fill='x', pady=(0, 10))
        
        # 自动保存
        self.auto_save_var = tk.BooleanVar(value=self.settings['auto_save'])
        ttk.Checkbutton(
            display_frame,
            text="自动保存标注结果",
            variable=self.auto_save_var
        ).pack(anchor='w', pady=(0, 5))
        
        # 显示置信�?
        self.show_confidence_var = tk.BooleanVar(value=self.settings['show_confidence'])
        ttk.Checkbutton(
            display_frame,
            text="显示置信度信息",
            variable=self.show_confidence_var
        ).pack(anchor='w')
    
    def _create_buttons(self, parent):
        """创建按钮区域"""
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill='x', pady=(10, 0))
        
        ttk.Button(button_frame, text="取消", command=self._on_cancel).pack(side='right', padx=(5, 0))
        ttk.Button(button_frame, text="确定", command=self._on_ok).pack(side='right')
        ttk.Button(button_frame, text="重置", command=self._on_reset).pack(side='left')
    
    def _browse_model_file(self):
        """浏览YOLO模型文件"""
        file_path = filedialog.askopenfilename(
            title="选择YOLO模型文件",
            filetypes=[
                ("YOLO模型", "*.pt"),
                ("所有文件", "*.*")
            ],
            parent=self.dialog
        )
        
        if file_path:
            self.model_path_var.set(file_path)
            self._update_model_info()
    
    def _is_supported_model_format(self, file_path: str) -> bool:
        """检查文件是否为支持的YOLO模型格式"""
        if not file_path:
            return False
        file_extension = Path(file_path).suffix.lower()
        return file_extension == '.pt'
    
    def _update_model_info(self):
        """更新模型信息显示"""
        model_path = self.model_path_var.get()
        if not model_path:
            self.model_info_var.set("未选择模型文件")
            return
            
        if not os.path.exists(model_path):
            self.model_info_var.set("模型文件不存在")
            return
            
        # 检查文件格�?
        if not self._is_supported_model_format(model_path):
            file_extension = Path(model_path).suffix.lower()
            self.model_info_var.set(f"不支持的文件格式: {file_extension}。仅支持YOLO pt格式(.pt)")
            return
        
        try:
            # 获取文件大小
            file_size = os.path.getsize(model_path)
            size_mb = file_size / (1024 * 1024)
            
            # 获取文件�?
            file_name = Path(model_path).name
            
            info_text = f"文件: {file_name} ({size_mb:.1f} MB)\n格式: YOLO模型"
            self.model_info_var.set(info_text)
            
        except Exception as e:
            self.model_info_var.set(f"读取模型信息失败: {str(e)}")
            logger.warning(f"读取模型信息失败: {e}")
    
    def _on_conf_changed(self, value):
        """置信度阈值改变事件"""
        self.conf_label.config(text=f"{float(value):.2f}")
    
    def _on_nms_changed(self, value):
        """NMS阈值改变事件"""
        self.nms_label.config(text=f"{float(value):.2f}")
    
    def _on_ok(self):
        """确定按钮事件"""
        # 验证模型路径
        model_path = self.model_path_var.get().strip()
        if not model_path:
            messagebox.showerror("错误", "请输入或选择YOLO模型文件路径", parent=self.dialog)
            return
        
        # 收集设置
        self.result = {
            'model_path': model_path,
            'conf_threshold': self.conf_threshold_var.get(),
            'nms_threshold': self.nms_threshold_var.get(),
            'auto_save': self.auto_save_var.get(),
            'show_confidence': self.show_confidence_var.get()
        }
        
        self.dialog.destroy()
    
    def _on_cancel(self):
        """取消按钮事件"""
        self.result = None
        self.dialog.destroy()
    
    def _on_reset(self):
        """重置按钮事件"""
        # 重置为默认值
        self.model_path_var.set('')
        self.conf_threshold_var.set(0.5)
        self.nms_threshold_var.set(0.4)
        self.auto_save_var.set(True)
        self.show_confidence_var.set(True)
        
        # 更新显示
        self.conf_label.config(text="0.50")
        self.nms_label.config(text="0.40")
        self.model_info_var.set("未选择模型")
    
    def show(self):
        """显示对话框并返回结果"""
        # 等待对话框关闭
        self.dialog.wait_window()
        return self.result

class MainWindow:
    """主界面窗口类"""
    
    def __init__(self, root: tk.Tk):
        self.root = root
        
        # 设置窗口标题
        self.root.title("小陈的标注测试工具")
        
        # 初始化管理器
        self.project_manager = ProjectManager()
        self.config_manager = ConfigManager()
        
        # UI组件
        self.menu_bar = None
        self.toolbar = None
        self.image_canvas = None
        self.control_panel = None
        self.class_manager = None
        
        # 状态变量
        self.current_project_path = None
        self.unsaved_changes = False
        self.current_class_id = 0
        
        # YOLO推理相关
        self.yolo_inference = None
        self.yolo_settings = self.config_manager.get_yolo_settings()
        
        self._setup_ui()
        self._setup_shortcuts()
        
        # 设置窗口关闭处理
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        
        # 初始状态：禁用标注功能（没有项目时）
        self._enable_annotation_controls(False)
        
    def _on_closing(self):
        """窗口关闭处理"""
        try:
            if self.project_manager.is_modified:
                result = messagebox.askyesnocancel("保存项目", "项目已修改，是否保存修改？")
                if result is True:
                    self.save_project()
                elif result is None:
                    return
            
            try:
                self.config_manager.save_config()
                logger.info("配置已保存")
            except Exception as e:
                logger.error(f"保存配置失败: {e}")
            
            logger.info("关闭YOLO图像标注工具")
            self.root.destroy()
        except Exception as e:
            logger.error(f"关闭应用程序时出错: {e}")
            self.root.destroy()
        
    def _setup_ui(self):
        """设置用户界面"""
        # 创建主框架
        self.main_frame = ttk.Frame(self.root)
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 创建菜单栏
        self._setup_menu()
        
        # 创建工具栏
        self._setup_toolbar()
        
        # 创建主要内容区域
        self.content_frame = ttk.Frame(self.main_frame)
        self.content_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 配置网格权重 - 使用权重比例控制宽度
        self.content_frame.grid_columnconfigure(0, weight=1)  # 左侧面板权重1
        self.content_frame.grid_columnconfigure(1, weight=2)  # 中央区域权重2
        self.content_frame.grid_columnconfigure(2, weight=1)  # 右侧面板权重1
        self.content_frame.grid_rowconfigure(0, weight=1)  # 主编辑区域
        self.content_frame.grid_rowconfigure(1, weight=0)  # 预览区域固定高度
        
        # 左侧面板
        self.left_panel = ttk.Frame(self.content_frame)
        self.left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
        
        # 设置类别管理面板
        self._setup_class_panel(self.left_panel)
        
        # 中央图片预览区
        self.image_canvas = ImageCanvas(self.content_frame)
        self.image_canvas.grid(row=0, column=1, sticky="nsew", padx=5)
        
        # 设置ImageCanvas回调函数
        self.image_canvas.on_annotation_added = self._on_annotation_added
        self.image_canvas.on_annotation_selected = self._on_annotation_selected
        self.image_canvas.on_annotation_deleted = self._on_annotation_deleted
        self.image_canvas.on_annotation_modified = self._on_annotation_modified
        
        # 右侧控制面板
        right_panel = ttk.Frame(self.content_frame)
        right_panel.grid(row=0, column=2, sticky="nsew", padx=(5, 0))
        
        # 设置控制面板
        self._setup_control_panel(right_panel)
        self._setup_annotation_panel(right_panel)
        
        # 底部图片预览区域
        self._setup_image_preview_panel()
        
    def _setup_control_panel(self, parent):
        """设置控制面板"""
        control_frame = ttk.LabelFrame(parent, text="控制面板", padding=5)
        control_frame.pack(fill='x', pady=(0, 5))
        
        # 图片导航
        nav_frame = ttk.Frame(control_frame)
        nav_frame.pack(fill='x', pady=(0, 5))
        
        ttk.Button(nav_frame, text="上一张", command=self.prev_image).pack(side='left', padx=(0, 5))
        ttk.Button(nav_frame, text="下一张", command=self.next_image).pack(side='left', padx=(0, 5))
        ttk.Button(nav_frame, text="删除图片", command=self.delete_current_image).pack(side='left', padx=(5, 0))
        
        # 图片目录信息
        self.image_directory_var = tk.StringVar(value="目录: 未加载")
        ttk.Label(
            control_frame,
            textvariable=self.image_directory_var,
            font=('TkDefaultFont', 9, 'bold')
        ).pack(fill='x', pady=(5, 0))
        
        # 图片信息
        self.image_info_var = tk.StringVar(value="未加载图片")
        ttk.Label(control_frame, textvariable=self.image_info_var).pack(fill='x', pady=(2, 0))
        
        # 图片分辨率信息
        self.image_resolution_var = tk.StringVar(value="分辨率: -")
        ttk.Label(control_frame, textvariable=self.image_resolution_var).pack(fill='x', pady=(2, 0))
        
        # 缩放控制
        zoom_frame = ttk.Frame(control_frame)
        zoom_frame.pack(fill='x', pady=(5, 0))
        
        ttk.Button(zoom_frame, text="放大", command=self.zoom_in).pack(side='left', padx=(0, 5))
        ttk.Button(zoom_frame, text="缩小", command=self.zoom_out).pack(side='left', padx=(0, 5))
        ttk.Button(zoom_frame, text="适应窗口", command=self.fit_to_window).pack(side='left')
        
    def _setup_class_panel(self, parent):
        """设置类别管理面板"""
        # 模型选择面板
        model_frame = ttk.LabelFrame(parent, text="模型管理", padding=5)
        model_frame.pack(fill='x', pady=(0, 5), expand=False)
        
        # 模型选择下拉框
        model_select_frame = ttk.Frame(model_frame)
        model_select_frame.pack(fill='x', pady=(0, 5))
        
        ttk.Label(model_select_frame, text="选择模型:").pack(side='left')
        self.model_var = tk.StringVar()
        self.model_combobox = ttk.Combobox(
            model_select_frame,
            textvariable=self.model_var,
            state='readonly'
        )
        self.model_combobox.pack(side='left', padx=(5, 0), fill='x', expand=True)
        self.model_combobox.bind('<<ComboboxSelected>>', self.on_model_selected)
        
        # 模型类别显示区域
        model_classes_frame = ttk.LabelFrame(model_frame, text="当前模型支持的检测类别", padding=3)
        model_classes_frame.pack(fill='x', pady=(5, 0))
        
        # 模型类别标签
        self.model_classes_label = ttk.Label(
            model_classes_frame,
            text="请选择模型查看支持的类别",
            font=('Arial', 8),
            foreground='blue',
            wraplength=200
        )
        self.model_classes_label.pack(fill='x', pady=2)
        
        # 模型操作按钮
        model_btn_frame = ttk.Frame(model_frame)
        model_btn_frame.pack(fill='x')
        
        ttk.Button(model_btn_frame, text="添加模型", command=self.add_model).pack(side='left', padx=(0, 5))
        ttk.Button(model_btn_frame, text="模型设置", command=self.show_model_settings).pack(side='left', padx=(0, 5))
        ttk.Button(model_btn_frame, text="删除模型", command=self.delete_model).pack(side='left')
        
        # AI标注功能按钮
        ai_annotation_frame = ttk.LabelFrame(model_frame, text="AI标注功能", padding=5)
        ai_annotation_frame.pack(fill='x', pady=(5, 0))
        
        ai_btn_frame = ttk.Frame(ai_annotation_frame)
        ai_btn_frame.pack(fill='x')
        
        ttk.Button(ai_btn_frame, text="半自动标注", command=self.semi_auto_annotation).pack(side='left', padx=(0, 5))
        ttk.Button(ai_btn_frame, text="自动标注", command=self.auto_annotation).pack(side='left', padx=(0, 5))
        
        # 错误挖掘模式切换按钮
        self.error_mining_mode = False  # 错误挖掘模式状态
        
        # 创建错误挖掘按钮样式
        style = ttk.Style()
        style.configure("ErrorMining.TButton", foreground="black")
        
        self.error_mining_btn = ttk.Button(ai_btn_frame, text="错误挖掘", 
                                          command=self.toggle_error_mining_mode,
                                          style="ErrorMining.TButton")
        self.error_mining_btn.pack(side='left')
        
        # 项目类别管理面板
        class_frame = ttk.LabelFrame(parent, text="项目类别管理", padding=5)
        class_frame.pack(fill='x', pady=(5, 5))
        
        # 添加说明标签
        info_label = ttk.Label(
            class_frame, 
            text="项目类别：定义本项目需要标注的目标类别",
            font=('Arial', 8),
            foreground='gray'
        )
        info_label.pack(fill='x', pady=(0, 5))
        
        # 类别列表
        self.class_listbox = tk.Listbox(class_frame, height=6, selectmode='single')
        self.class_listbox.pack(fill='x', pady=(0, 5))
        self.class_listbox.bind('<<ListboxSelect>>', self.on_class_selected)
        
        # 类别操作按钮
        class_btn_frame = ttk.Frame(class_frame)
        class_btn_frame.pack(fill='x')
        
        ttk.Button(class_btn_frame, text="添加项目类别", command=self.add_class).pack(side='left', padx=(0, 5))
        ttk.Button(class_btn_frame, text="删除项目类别", command=self.delete_class).pack(side='left', padx=(0, 5))
        ttk.Button(class_btn_frame, text="导入类别", command=self.import_classes).pack(side='left', padx=(0, 10))
        ttk.Button(class_btn_frame, text="上移", command=self.move_class_up).pack(side='left', padx=(0, 5))
        ttk.Button(class_btn_frame, text="下移", command=self.move_class_down).pack(side='left', padx=(0, 5))
        ttk.Button(class_btn_frame, text="编辑颜色", command=self.edit_class_color).pack(side='left')
        
    def _setup_annotation_panel(self, parent):
        """设置标注列表面板"""
        annotation_frame = ttk.LabelFrame(parent, text="标注列表", padding=5)
        annotation_frame.pack(fill='both', expand=True)
        
        # 标注列表
        self.annotation_listbox = tk.Listbox(annotation_frame, selectmode='single')
        self.annotation_listbox.pack(fill='both', expand=True, pady=(0, 5))
        self.annotation_listbox.bind('<<ListboxSelect>>', self.on_annotation_selected)
        
        # 标注操作按钮
        ann_btn_frame = ttk.Frame(annotation_frame)
        ann_btn_frame.pack(fill='x')
        
        ttk.Button(ann_btn_frame, text="删除标注", command=self.delete_annotation).pack(side='left', padx=(0, 5))
        ttk.Button(ann_btn_frame, text="清空标注", command=self.clear_annotations).pack(side='left')
        
    def _setup_image_preview_panel(self):
        """设置底部图片预览面板"""
        # 创建预览面板框架
        preview_frame = ttk.LabelFrame(self.content_frame, text="图片预览", padding=5)
        preview_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        
        # 创建滚动区域
        preview_canvas = tk.Canvas(preview_frame, height=80, bg='white')
        preview_scrollbar = ttk.Scrollbar(preview_frame, orient="horizontal", command=preview_canvas.xview)
        preview_canvas.configure(xscrollcommand=preview_scrollbar.set)
        
        # 保存滚动条引用
        self.preview_scrollbar = preview_scrollbar
        
        # 创建内部框架用于放置缩略图
        self.preview_inner_frame = ttk.Frame(preview_canvas)
        preview_canvas.create_window((0, 0), window=self.preview_inner_frame, anchor="nw")
        
        # 布局滚动组件
        preview_canvas.pack(side="top", fill="x", expand=True)
        preview_scrollbar.pack(side="bottom", fill="x")
        
        # 绑定滚动事件
        def _on_mousewheel(event):
            preview_canvas.xview_scroll(int(-1 * (event.delta / 120)), "units")
            # 触发虚拟滚动更新
            self.root.after_idle(self._on_preview_scroll)
        preview_canvas.bind("<MouseWheel>", _on_mousewheel)
        
        # 绑定滚动条事件
        def _on_scrollbar_command(*args):
            # 先更新画布视图
            preview_canvas.xview(*args)
            # 立即触发虚拟滚动更新（滑块滚动需要立即响应）
            self._calculate_visible_range()
            self._load_visible_thumbnails()
        preview_scrollbar.configure(command=_on_scrollbar_command)
        
        # 绑定画布配置事件
        def _on_canvas_configure(event):
            self.root.after_idle(self._on_preview_canvas_configure, event)
        preview_canvas.bind("<Configure>", _on_canvas_configure)
        
        # 存储预览相关变量
        self.preview_canvas = preview_canvas
        self.current_preview_index = -1
        self.thumbnail_cache = {}
        self.thumbnail_labels = {}
        self.visible_range = (0, 0)
        self.thumbnail_width = 80
        self.thumbnail_height = 60
        self.thumbnail_spacing = 84
        
    def _setup_menu(self):
        """设置菜单栏"""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # 文件菜单
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="新建项目", command=self.new_project, accelerator="Ctrl+N")
        file_menu.add_command(label="打开项目", command=self.open_project, accelerator="Ctrl+O")
        file_menu.add_separator()
        file_menu.add_command(label="导入图片", command=self.import_images)
        file_menu.add_command(label="导入图集", command=self.import_image_folder)
        file_menu.add_command(label="导入YOLO标注", command=self.import_yolo_annotations)
        file_menu.add_separator()
        file_menu.add_command(label="导入类别", command=self.import_classes)
        file_menu.add_separator()
        file_menu.add_command(label="保存", command=self.save_project, accelerator="Ctrl+S")
        file_menu.add_command(label="导出标注", command=self.export_annotations, accelerator="Ctrl+E")
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.on_closing)
        
        # 编辑菜单
        edit_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="编辑", menu=edit_menu)
        edit_menu.add_command(label="撤销", command=self.undo, accelerator="Ctrl+Z")
        edit_menu.add_command(label="重做", command=self.redo, accelerator="Ctrl+Y")
        edit_menu.add_separator()
        edit_menu.add_command(label="删除标注", command=self.delete_annotation, accelerator="Delete")
        edit_menu.add_command(label="清空标注", command=self.clear_annotations)
        
        # 视图菜单
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="视图", menu=view_menu)
        view_menu.add_command(label="放大", command=self.zoom_in, accelerator="Ctrl++")
        view_menu.add_command(label="缩小", command=self.zoom_out, accelerator="Ctrl+-")
        view_menu.add_command(label="实际大小", command=self.actual_size, accelerator="Ctrl+1")
        view_menu.add_command(label="适应窗口", command=self.fit_to_window, accelerator="Ctrl+0")
        
        # 帮助菜单
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="快捷键", command=self.show_shortcuts)
        help_menu.add_command(label="关于", command=self.show_about)
        
    def _setup_toolbar(self):
        """设置工具栏"""
        toolbar = ttk.Frame(self.main_frame)
        toolbar.pack(fill='x', padx=5, pady=(5, 0))
        
        # 项目操作
        ttk.Button(toolbar, text="新建项目", command=self.new_project).pack(side='left', padx=(0, 5))
        ttk.Button(toolbar, text="打开项目", command=self.open_project).pack(side='left', padx=(0, 5))
        ttk.Button(toolbar, text="保存", command=self.save_project).pack(side='left', padx=(0, 5))
        
        ttk.Separator(toolbar, orient='vertical').pack(side='left', fill='y', padx=5)
        
        # 图片操作
        ttk.Button(toolbar, text="导入图片", command=self.import_images).pack(side='left', padx=(0, 5))
        ttk.Button(toolbar, text="导入图集", command=self.import_image_folder).pack(side='left', padx=(0, 5))
        ttk.Button(toolbar, text="导入YOLO标注", command=self.import_yolo_annotations).pack(side='left', padx=(0, 5))
        
    def _setup_shortcuts(self):
        """设置快捷键"""
        # 文件操作
        self.root.bind('<Control-n>', lambda e: self.new_project())
        self.root.bind('<Control-o>', lambda e: self.open_project())
        self.root.bind('<Control-s>', lambda e: self.save_project())
        self.root.bind('<Control-e>', lambda e: self.export_annotations())
        
        # 编辑操作
        self.root.bind('<Control-z>', lambda e: self.undo())
        self.root.bind('<Control-y>', lambda e: self.redo())
        self.root.bind('<Delete>', lambda e: self.delete_annotation())
        
        # 视图操作
        self.root.bind('<Control-plus>', lambda e: self.zoom_in())
        self.root.bind('<Control-minus>', lambda e: self.zoom_out())
        self.root.bind('<Control-Key-0>', lambda e: self.fit_to_window())
        self.root.bind('<Control-Key-1>', lambda e: self.actual_size())
        
        # 图片导航
        self.root.bind('<Left>', lambda e: self.prev_image())
        self.root.bind('<Right>', lambda e: self.next_image())
        
        # 图片管理
        self.root.bind('<Shift-Delete>', lambda e: self.delete_current_image())
         
    # 项目管理方法
    def new_project(self):
        """创建新项目"""
        project_dir = filedialog.askdirectory(title="选择项目目录")
        if project_dir:
            try:
                # 先关闭当前项目，清空所有数据
                if self.project_manager.is_project_open():
                    self.project_manager.close_project()
                    logger.info("已关闭当前项目")
                
                # 清理界面缓存和显示
                self._clear_thumbnail_cache()
                self._clear_ui_state()
                
                # 创建项目
                self.project_manager.create_project(project_dir)
                logger.info(f"项目创建完成: {project_dir}")
                
                # 项目创建成功后启用标注功能
                self._enable_annotation_controls(True)
                
                # 更新界面状态
                self._update_ui_state()
                
                # 新建项目时，由于没有图片，不需要加载当前图片
                # 清空画布并显示提示信息
                self.image_canvas.clear_image()
                self._update_image_info()
                self._update_annotation_list()
                
                # 提示用户导入图片（不自动打开导入对话框）
                messagebox.showinfo("项目创建成功", 
                    "项目创建成功！\n\n请使用 '导入图片' 或 '导入图集' 功能添加图片到项目中。")
                
                logger.info(f"新项目创建并打开成功: {project_dir}")
                    
            except Exception as e:
                logger.error(f"创建项目失败: {e}")
                messagebox.showerror("错误", f"创建项目失败: {str(e)}")
                
    def open_project(self):
        """打开项目"""
        project_file = filedialog.askopenfilename(
            title="选择项目文件",
            filetypes=[("项目文件", "*.json")]
        )
        if project_file:
            try:
                # 先关闭当前项目
                if self.project_manager.is_project_open():
                    self.project_manager.close_project()
                    logger.info("已关闭当前项目")
                
                # 清理界面缓存和显示
                self._clear_thumbnail_cache()
                self._clear_ui_state()
                
                # 加载项目
                self.project_manager.load_project(project_file)
                logger.info(f"项目加载完成: {project_file}")
                
                # 验证项目数据完整性
                if self._validate_project_data():
                    self._update_ui_state()
                    # 确保加载第一张图片
                    if self.project_manager.project_data.get('image_annotations'):
                        self.project_manager.current_image_index = 0
                        self._load_current_image()
                else:
                    # 延迟更新UI，给项目数据加载更多时间
                    self.root.after(500, self._delayed_ui_update)
                
                # 启用标注功能
                self._enable_annotation_controls(True)
                
                messagebox.showinfo("成功", "项目打开成功！")
                logger.info(f"项目打开成功: {project_file}")
            except Exception as e:
                logger.error(f"打开项目失败: {e}")
                messagebox.showerror("错误", f"打开项目失败: {str(e)}")
                
    def _validate_project_data(self):
        """验证项目数据完整性"""
        try:
            if not self.project_manager or not self.project_manager.project:
                logger.debug("项目管理器或项目对象为空")
                return False
            
            # 检查类别数据
            classes = self.project_manager.get_classes()
            logger.debug(f"验证项目数据 - 类别数量: {len(classes) if classes else 0}")
            
            return classes is not None
        except Exception as e:
            logger.warning(f"验证项目数据时出错: {e}")
            return False
            
    def _delayed_ui_update(self):
        """延迟UI更新"""
        try:
            if self._validate_project_data():
                self._update_ui_state()
                # 确保加载第一张图片
                if self.project_manager.project_data.get('image_annotations'):
                    self.project_manager.current_image_index = 0
                    self._load_current_image()
                logger.info("延迟UI更新成功")
            else:
                # 再次延迟更新
                self.root.after(1000, self._final_ui_update)
                logger.debug("项目数据仍未就绪，再次延迟更新")
        except Exception as e:
            logger.error(f"延迟UI更新失败: {e}")
            
    def _final_ui_update(self):
        """最终UI更新尝试"""
        try:
            self._update_ui_state()
            # 确保加载第一张图片
            if self.project_manager.project_data.get('image_annotations'):
                self.project_manager.current_image_index = 0
                self._load_current_image()
            logger.info("最终UI更新完成")
        except Exception as e:
            logger.error(f"最终UI更新失败: {e}")
            
    def save_project(self):
        """保存项目"""
        try:
            if self.project_manager.save_project():
                messagebox.showinfo("成功", "项目保存成功")
                logger.info("项目保存成功")
        except Exception as e:
            logger.error(f"保存项目失败: {e}")
            messagebox.showerror("错误", f"保存项目失败: {str(e)}")
            
    # 图片管理方法
    def import_images(self):
        """导入图片"""
        file_paths = filedialog.askopenfilenames(
            title="选择图片文件",
            filetypes=[
                ("图片文件", "*.jpg *.jpeg *.png *.bmp *.tiff *.gif"),
                ("所有文件", "*.*")
            ]
        )
        if file_paths:
            try:
                self.project_manager.import_images(file_paths)
                self._update_ui_state()
                # 导入图片后加载第一张图片
                self._load_current_image()
                messagebox.showinfo("成功", f"成功导入 {len(file_paths)} 张图片")
                logger.info(f"导入图片成功: {len(file_paths)} 张")
            except Exception as e:
                logger.error(f"导入图片失败: {e}")
                messagebox.showerror("错误", f"导入图片失败: {str(e)}")
                
    def import_image_folder(self):
        """导入图片文件夹"""
        folder_path = filedialog.askdirectory(title="选择图片文件夹")
        if folder_path:
            try:
                count = self.project_manager.import_image_folder(folder_path)
                self._update_ui_state()
                # 导入图片后加载第一张图片
                self._load_current_image()
                messagebox.showinfo("成功", f"成功导入 {count} 张图片")
                logger.info(f"导入图片文件夹成功: {count} 张")
            except Exception as e:
                logger.error(f"导入图片文件夹失败: {e}")
                messagebox.showerror("错误", f"导入图片文件夹失败: {str(e)}")
                
    def import_classes(self):
        """导入类别"""
        if not self.project_manager.project_data:
            messagebox.showwarning("警告", "请先创建或打开项目")
            return
            
        file_path = filedialog.askopenfilename(
            title="选择类别文件",
            filetypes=[
                ("文本文件", "*.txt"),
                ("所有文件", "*.*")
            ]
        )
        if file_path:
            try:
                count = self.project_manager.import_classes_from_file(file_path)
                self._update_class_list()
                messagebox.showinfo("成功", f"成功导入 {count} 个类别")
                logger.info(f"导入类别成功: {count} 个")
            except Exception as e:
                logger.error(f"导入类别失败: {e}")
                messagebox.showerror("错误", f"导入类别失败: {str(e)}")
                
    def import_yolo_annotations(self):
        """导入YOLO标注"""
        folder_path = filedialog.askdirectory(title="选择YOLO标注文件夹")
        if folder_path:
            try:
                count = self.project_manager.import_yolo_annotations(folder_path)
                self._update_ui_state()
                messagebox.showinfo("成功", f"成功导入 {count} 个标注文件")
                logger.info(f"导入YOLO标注成功: {count} 个")
            except Exception as e:
                logger.error(f"导入YOLO标注失败: {e}")
                messagebox.showerror("错误", f"导入YOLO标注失败: {str(e)}")
                
    def export_annotations(self):
        """导出标注"""
        export_dir = filedialog.askdirectory(title="选择导出目录")
        if export_dir:
            try:
                count = self.project_manager.export_annotations(export_dir)
                messagebox.showinfo("成功", f"成功导出 {count} 个标注文件")
                logger.info(f"导出标注成功: {count} 个")
            except Exception as e:
                logger.error(f"导出标注失败: {e}")
                messagebox.showerror("错误", f"导出标注失败: {str(e)}")
                
    # 图片导航方法
    def prev_image(self):
        """上一张图片"""
        if self.project_manager.prev_image():
            self._load_current_image()
            logger.debug("切换到上一张图片")
            
    def next_image(self):
        """下一张图片"""
        if self.project_manager.next_image():
            self._load_current_image()
            logger.debug("切换到下一张图片")
            
    def delete_current_image(self):
        """删除当前图片"""
        if not self.project_manager.project_data:
            messagebox.showwarning("警告", "没有打开的项目")
            return
            
        current_image = self.project_manager.get_current_image()
        if not current_image:
            messagebox.showwarning("警告", "没有当前图片")
            return
            
        # 确认删除
        result = messagebox.askyesno(
            "确认删除",
            f"确定要删除图片 '{MainWindow.get_display_filename(current_image)}' 吗？\n\n注意：这将同时删除该图片的所有标注信息。"
        )
        
        if result:
            try:
                self.project_manager.delete_current_image()
                self._update_ui_state()
                self._load_current_image()
                messagebox.showinfo("成功", "图片删除成功")
                logger.info(f"删除图片成功: {current_image}")
            except Exception as e:
                logger.error(f"删除图片失败: {e}")
                messagebox.showerror("错误", f"删除图片失败: {str(e)}")
                
    # 视图控制方法
    def zoom_in(self):
        """放大"""
        self.image_canvas.zoom_in()
        logger.debug("放大图片")
        
    def zoom_out(self):
        """缩小"""
        self.image_canvas.zoom_out()
        logger.debug("缩小图片")
        
    def actual_size(self):
        """实际大小"""
        self.image_canvas.actual_size()
        logger.debug("显示实际大小")
        
    def fit_to_window(self):
        """适应窗口"""
        self.image_canvas.fit_to_window()
        logger.debug("适应窗口大小")
        
    # 类别管理方法
    def add_class(self):
        """添加类别"""
        class_name = simpledialog.askstring("添加类别", "请输入类别名称:")
        if class_name:
            # 选择颜色
            color = colorchooser.askcolor(title="选择类别颜色")
            if color[1]:  # 如果选择了颜色
                try:
                    logger.info(f"开始添加类别: {class_name}, 颜色: {color[1]}")
                    
                    # 检查项目是否已打开
                    if not self.project_manager.project:
                        error_msg = "没有打开的项目，无法添加类别"
                        logger.error(error_msg)
                        messagebox.showerror("错误", error_msg)
                        return
                    
                    # 添加类别
                    result = self.project_manager.add_class(class_name, color[1])
                    
                    if result:
                        # 更新类别列表
                        self._update_class_list()
                        
                        # 显示成功消息
                        success_msg = f"成功添加类别: {class_name}"
                        logger.info(success_msg)
                        messagebox.showinfo("成功", success_msg)
                    else:
                        error_msg = f"添加类别失败: {class_name}"
                        logger.error(error_msg)
                        messagebox.showerror("错误", error_msg)
                        
                except Exception as e:
                    error_msg = f"添加类别时发生错误: {str(e)}"
                    logger.error(error_msg)
                    messagebox.showerror("错误", error_msg)
                    
    def delete_class(self):
        """删除类别"""
        selection = self.class_listbox.curselection()
        if selection:
            class_id = selection[0]
            try:
                # 获取类别名称用于确认
                classes = self.project_manager.get_classes()
                if classes and class_id < len(classes):
                    class_name = classes[class_id]['name']
                    
                    # 确认删除
                    result = messagebox.askyesno(
                        "确认删除",
                        f"确定要删除类别 '{class_name}' 吗？\n\n注意：这将同时删除所有使用该类别的标注。"
                    )
                    
                    if result:
                        self.project_manager.delete_class(class_id)
                        self._update_class_list()
                        self._update_annotation_list()
                        messagebox.showinfo("成功", "类别删除成功")
                        logger.info(f"删除类别成功: {class_name}")
            except Exception as e:
                logger.error(f"删除类别失败: {e}")
                messagebox.showerror("错误", f"删除类别失败: {str(e)}")
        else:
            messagebox.showwarning("警告", "请先选择要删除的类别")
            
    # 新增：类别上移
    def move_class_up(self):
        selection = self.class_listbox.curselection()
        if not selection:
            messagebox.showwarning("警告", "请先选择一个项目类别")
            return
        i = selection[0]
        if i <= 0:
            return
        classes = self.project_manager.get_classes() or []
        ids = [c['id'] for c in classes]
        ids[i-1], ids[i] = ids[i], ids[i-1]
        if self.project_manager.reorder_classes(ids):
            self.current_class_id = i - 1
            self._update_class_list()
            self.class_listbox.selection_set(self.current_class_id)
            self.on_class_selected(None)
            logger.info("类别上移成功")
        else:
            messagebox.showerror("错误", "类别排序失败")
    
    # 新增：类别下移
    def move_class_down(self):
        selection = self.class_listbox.curselection()
        if not selection:
            messagebox.showwarning("警告", "请先选择一个项目类别")
            return
        i = selection[0]
        classes = self.project_manager.get_classes() or []
        if i >= len(classes) - 1:
            return
        ids = [c['id'] for c in classes]
        ids[i], ids[i+1] = ids[i+1], ids[i]
        if self.project_manager.reorder_classes(ids):
            self.current_class_id = i + 1
            self._update_class_list()
            self.class_listbox.selection_set(self.current_class_id)
            self.on_class_selected(None)
            logger.info("类别下移成功")
        else:
            messagebox.showerror("错误", "类别排序失败")
    
    # 新增：编辑类别颜色
    def edit_class_color(self):
        selection = self.class_listbox.curselection()
        if not selection:
            messagebox.showwarning("警告", "请先选择一个项目类别")
            return
        i = selection[0]
        classes = self.project_manager.get_classes() or []
        if i >= len(classes):
            return
        initial_color = classes[i].get('color') or "#FF0000"
        chosen = colorchooser.askcolor(title="选择类别颜色", color=initial_color)
        color_hex = chosen[1] if chosen else None
        if color_hex:
            if self.project_manager.update_class_color(i, color_hex):
                self._update_class_list()
                # 立即刷新画布以应用颜色
                current_image = self.project_manager.get_current_image()
                if current_image:
                    annotations = self.project_manager.get_image_annotations(current_image)
                    self.image_canvas.load_annotations(annotations)
                logger.info("类别颜色更新成功")
            else:
                messagebox.showerror("错误", "更新类别颜色失败")
            
    def on_class_selected(self, event):
        """类别选择事件"""
        selection = self.class_listbox.curselection()
        if selection:
            self.current_class_id = selection[0]
            # 设置ImageCanvas的当前类别
            self.image_canvas.set_current_class(self.current_class_id)
            logger.debug(f"选择类别: {self.current_class_id}")
            
    # 标注管理方法
    def delete_annotation(self):
        """删除标注"""
        selection = self.annotation_listbox.curselection()
        if selection:
            annotation_index = selection[0]
            try:
                # 获取当前图片的标注列表
                current_image = self.project_manager.get_current_image()
                if current_image:
                    annotations = self.project_manager.get_image_annotations(current_image)
                    if annotations and annotation_index < len(annotations):
                        # 删除标注
                        del annotations[annotation_index]
                        
                        # 保存更改
                        self.project_manager.save_image_annotations(current_image, annotations)
                        
                        # 更新显示
                        self._update_annotation_list()
                        self.image_canvas.load_annotations(annotations)
                        
                        logger.info(f"删除标注成功: 索引 {annotation_index}")
            except Exception as e:
                logger.error(f"删除标注失败: {e}")
                messagebox.showerror("错误", f"删除标注失败: {str(e)}")
        else:
            messagebox.showwarning("警告", "请先选择要删除的标注")
            
    def clear_annotations(self):
        """清空标注"""
        current_image = self.project_manager.get_current_image()
        if current_image:
            # 确认清空
            result = messagebox.askyesno(
                "确认清空",
                "确定要清空当前图片的所有标注吗？"
            )
            
            if result:
                try:
                    # 清空标注
                    self.project_manager.save_image_annotations(current_image, [])
                    
                    # 更新显示
                    self._update_annotation_list()
                    self.image_canvas.load_annotations([])
                    
                    messagebox.showinfo("成功", "标注清空成功")
                    logger.info("清空标注成功")
                except Exception as e:
                    logger.error(f"清空标注失败: {e}")
                    messagebox.showerror("错误", f"清空标注失败: {str(e)}")
        else:
            messagebox.showwarning("警告", "没有当前图片")
            
    def on_annotation_selected(self, event):
        """标注选择事件"""
        selection = self.annotation_listbox.curselection()
        if selection:
            annotation_index = selection[0]
            # 在ImageCanvas中高亮显示选中的标注
            self.image_canvas.select_annotation(annotation_index)
            logger.debug(f"选择标注: {annotation_index}")
            
    # AI标注方法
    def semi_auto_annotation(self):
        """半自动标注"""
        try:
            # 检查是否有当前图片
            current_image = self.project_manager.get_current_image()
            if not current_image:
                messagebox.showwarning("警告", "没有当前图片")
                return
            
            # 检查YOLO模型
            if not self._check_yolo_model():
                return
            
            # 运行YOLO推理
            results = self._run_yolo_inference(current_image)
            if results:
                # 显示结果供用户选择
                self._show_annotation_results(results)
                logger.info("半自动标注完成")
            else:
                messagebox.showinfo("信息", "未检测到任何目标")
                
        except Exception as e:
            logger.error(f"半自动标注失败: {e}")
            messagebox.showerror("错误", f"半自动标注失败: {str(e)}")
            
    def auto_annotation(self):
        """自动标注"""
        try:
            # 检查是否有图片
            if not self.project_manager.project_data or not self.project_manager.project_data.get('image_annotations'):
                messagebox.showwarning("警告", "没有图片可以标注")
                return
            
            # 检查YOLO模型
            if not self._check_yolo_model():
                return
            
            # 确认自动标注
            result = messagebox.askyesno(
                "确认自动标注",
                "确定要对所有图片进行自动标注吗？\n\n注意：这可能会覆盖现有的标注。"
            )
            
            if result:
                self._run_batch_annotation()
                
        except Exception as e:
            logger.error(f"自动标注失败: {e}")
            messagebox.showerror("错误", f"自动标注失败: {str(e)}")
            
    def on_closing(self):
        """窗口关闭事件"""
        try:
            # 检查是否有未保存的修改
            if hasattr(self.project_manager, 'is_modified') and self.project_manager.is_modified:
                result = messagebox.askyesnocancel(
                    "保存项目",
                    "项目已修改，是否保存修改？"
                )
                if result is True:  # 保存
                    self.save_project()
                elif result is None:  # 取消
                    return
            
            # 保存配置
            try:
                self.config_manager.save_config()
                logger.info("配置保存成功")
            except Exception as e:
                logger.error(f"保存配置失败: {e}")
            
            # 关闭项目
            if self.project_manager:
                self.project_manager.close_project()
            
            logger.info("应用程序正常关闭")
            self.root.destroy()
            
        except Exception as e:
            logger.error(f"关闭应用程序时出错: {e}")
            self.root.destroy()
            
    # 编辑操作方法
    def undo(self):
        """撤销"""
        # TODO: 实现撤销功能
        logger.debug("撤销操作")
        
    def redo(self):
        """重做"""
        # TODO: 实现重做功能
        logger.debug("重做操作")
        
    # 设置和帮助方法
    def show_settings(self):
        """显示YOLO设置"""
        dialog = YOLOSettingsDialog(self.root, self.yolo_settings)
        result = dialog.show()
        
        if result:
            self.yolo_settings = result
            self.config_manager.save_yolo_settings(result)
            logger.info("YOLO设置已更新")
            
    def show_shortcuts(self):
        """显示快捷键"""
        shortcuts_text = (
            "快捷键列表：\n\n"
            "文件操作：\n"
            "  Ctrl+N - 新建项目\n"
            "  Ctrl+O - 打开项目\n"
            "  Ctrl+S - 保存项目\n"
            "  Ctrl+E - 导出标注\n\n"
            "编辑操作：\n"
            "  Ctrl+Z - 撤销\n"
            "  Ctrl+Y - 重做\n"
            "  Delete - 删除标注\n\n"
            "视图操作：\n"
            "  Ctrl++ - 放大\n"
            "  Ctrl+- - 缩小\n"
            "  Ctrl+0 - 适应窗口\n"
            "  Ctrl+1 - 实际大小\n\n"
            "图片导航：\n"
            "  ← - 上一张图片\n"
            "  → - 下一张图片\n"
            "  Shift+Delete - 删除当前图片"
        )
        messagebox.showinfo("快捷键", shortcuts_text)

    def show_about(self):
        """显示关于"""
        about_text = (
            "YOLO图像标注工具 v1.0\n\n"
            "一个用于测试的图像标注工具，支持：\n"
            "• 手动标注\n"
            "• 半自动标注（基于YOLO pt模型）\n"
            "• 自动标注\n"
            "• 多种图片格式\n"
            "• YOLO格式导入导出\n\n"
            "开发者：小陈"
        )
        messagebox.showinfo("关于", about_text)
        
    # 内部方法
    def _update_ui_state(self):
        """更新界面状态"""
        self._update_model_list()
        self._update_class_list()
        self._update_annotation_list()
        self._update_image_info()
        self._update_image_preview()
        
    def _update_class_list(self):
        """更新类别列表 - 显示项目类别"""
        self.class_listbox.delete(0, tk.END)
        
        # 添加数据完整性检查
        if not self.project_manager or not self.project_manager.project:
            logger.debug("项目管理器或项目对象为空，跳过类别列表更新")
            # 清空类别状态
            self.current_class_id = None
            if hasattr(self.image_canvas, 'set_current_class'):
                self.image_canvas.set_current_class(None)
            return
        
        try:
            project_classes = self.project_manager.get_classes()
            logger.debug(f"获取到项目类别数量: {len(project_classes) if project_classes else 0}")
            
            if not project_classes:
                logger.debug("项目类别为空")
                # 清空类别状态
                self.current_class_id = None
                if hasattr(self.image_canvas, 'set_current_class'):
                    self.image_canvas.set_current_class(None)
                # 注意：不在这里禁用标注功能，让项目打开时的设置生效
                return
            
            # 添加类别到列表（显示序号）
            for i, class_info in enumerate(project_classes):
                self.class_listbox.insert(tk.END, f"{i+1}. {class_info['name']}")
            
            # 维持当前选择
            if project_classes:
                prev = self.current_class_id if self.current_class_id is not None else 0
                new_sel = min(prev, len(project_classes) - 1)
                self.class_listbox.selection_set(new_sel)
                self.current_class_id = new_sel
                
                # 设置ImageCanvas的类别信息
                if hasattr(self.image_canvas, 'set_current_class'):
                    self.image_canvas.set_current_class(new_sel)
                if hasattr(self.image_canvas, 'set_classes'):
                    self.image_canvas.set_classes(project_classes)
                if hasattr(self.image_canvas, 'set_annotation_enabled'):
                    self.image_canvas.set_annotation_enabled(True)
                    
                logger.debug(f"类别列表更新完成，选中类别索引: {new_sel}")
            
        except Exception as e:
            logger.error(f"更新类别列表时出错: {e}")
            # 出错时清空状态
            self.current_class_id = None
            if hasattr(self.image_canvas, 'set_current_class'):
                self.image_canvas.set_current_class(None)
            # 重试机制
            self.root.after(1000, self._retry_update_class_list)
            
    def _retry_update_class_list(self):
        """重试更新类别列表"""
        logger.debug("重试更新类别列表")
        self._update_class_list()
        
    def _update_annotation_list(self):
        """更新标注列表"""
        self.annotation_listbox.delete(0, tk.END)
        
        current_image = self.project_manager.get_current_image()
        if current_image:
            annotations = self.project_manager.get_image_annotations(current_image)
            classes = self.project_manager.get_classes()
            
            for i, annotation in enumerate(annotations):
                class_id = annotation.get('class_id', 0)
                class_name = classes[class_id]['name'] if classes and class_id < len(classes) else f"类别{class_id}"
                self.annotation_listbox.insert(tk.END, f"{i+1}. {class_name}")
                
    def _update_image_info(self):
        """更新图片信息"""
        current_image = self.project_manager.get_current_image()
        if current_image:
            # 获取图片索引和总数
            current_index = self.project_manager.get_current_image_index()
            total_images = self.project_manager.get_total_images()
            
            # 获取文件名
            filename = MainWindow.get_display_filename(current_image)
            
            # 更新图片信息
            info_text = f"图片: {filename} ({current_index + 1}/{total_images})"
            self.image_info_var.set(info_text)
            
            # 更新图片目录信息
            image_dir = os.path.dirname(current_image)
            dir_name = os.path.basename(image_dir)
            self.image_directory_var.set(f"目录: {dir_name}")
            
            # 更新图片分辨率
            self._update_image_resolution(current_image)
        else:
            self.image_info_var.set("未加载图片")
            self.image_directory_var.set("目录: 未加载")
            self.image_resolution_var.set("分辨率: -")
            
    def _update_image_preview(self):
        """更新图片预览区域 - 使用虚拟滚动"""
        if not self.project_manager or not self.project_manager.project_data:
            return
            
        # 修复：统一使用image_annotations获取图片列表
        image_annotations = self.project_manager.project_data.get('image_annotations', {})
        if not image_annotations:
            return
            
        # 清除画布
        self.preview_canvas.delete("all")
        
        # 计算总宽度并设置滚动区域
        total_width = len(image_annotations) * self.thumbnail_spacing + 20  # 添加边距
        self.preview_canvas.configure(scrollregion=(0, 0, total_width, self.thumbnail_height + 20))
        
        # 初始化虚拟滚动
        self._calculate_visible_range()
        self._load_visible_thumbnails()
        
        # 更新当前图片高亮
        self._update_thumbnail_highlight()
        
        # 滚动到当前图片
        self._scroll_to_current_image()
        
    def _calculate_visible_range(self):
        """计算可见范围内的缩略图索引"""
        if not self.project_manager or not self.project_manager.project_data:
            self.visible_range = (0, 0)
            return
            
        # 修复：统一使用image_annotations获取图片列表
        image_annotations = self.project_manager.project_data.get('image_annotations', {})
        if not image_annotations:
            self.visible_range = (0, 0)
            return
            
        # 获取画布可见区域
        canvas_width = self.preview_canvas.winfo_width()
        if canvas_width <= 1:  # 画布还未初始化
            canvas_width = 800  # 默认宽度
            
        # 获取当前滚动位置
        scroll_left, scroll_right = self.preview_canvas.xview()
        total_width = len(image_annotations) * self.thumbnail_spacing + 20
        
        # 计算可见区域的像素范围
        visible_left = scroll_left * total_width
        visible_right = scroll_right * total_width
        
        # 计算可见的缩略图索引范围（添加缓冲区）
        buffer_count = 5  # 缓冲区大小
        start_index = max(0, int(visible_left / self.thumbnail_spacing) - buffer_count)
        end_index = min(len(image_annotations), int(visible_right / self.thumbnail_spacing) + buffer_count + 1)
        
        self.visible_range = (start_index, end_index)
        
    def _load_visible_thumbnails(self):
        """加载可见范围内的缩略图"""
        if not self.project_manager or not self.project_manager.project_data:
            return
            
        # 修复：统一使用image_annotations获取图片列表
        image_annotations = self.project_manager.project_data.get('image_annotations', {})
        if not image_annotations:
            return
            
        start_index, end_index = self.visible_range
        
        # 清除不在可见范围内的缩略图
        self._cleanup_invisible_thumbnails(start_index, end_index)
        
        # 加载可见范围内的缩略图
        for i in range(start_index, end_index):
            if i < len(image_annotations) and i not in self.thumbnail_cache:
                self._load_single_thumbnail(i)
                
        # 更新画布上的缩略图显示
        self._update_thumbnail_display(start_index, end_index)
        
    def _cleanup_invisible_thumbnails(self, start_index, end_index):
        """清理不可见的缩略图以释放内存 - 优化版本"""
        if not hasattr(self, 'thumbnail_cache') or not self.thumbnail_cache:
            return
            
        # 保留当前可见范围外的一些缓存
        buffer_size = 15  # 增加缓冲区大小以减少频繁加载
        keep_start = max(0, start_index - buffer_size)
        # 修复：统一使用image_annotations获取图片数量
        image_annotations = self.project_manager.project_data.get('image_annotations', {})
        keep_end = min(len(image_annotations), end_index + buffer_size)
        
        # 清理超出保留范围的缓存
        indices_to_remove = []
        for index in list(self.thumbnail_cache.keys()):  # 使用list()避免字典大小改变错误
            if index < keep_start or index >= keep_end:
                indices_to_remove.append(index)
                
        # 批量删除以提高性能
        for index in indices_to_remove:
            if index in self.thumbnail_cache:
                del self.thumbnail_cache[index]
                
        # 记录内存清理信息
        if indices_to_remove:
            logger.debug(f"清理了 {len(indices_to_remove)} 个缩略图缓存，当前缓存数量: {len(self.thumbnail_cache)}")
                
    def _update_thumbnail_display(self, start_index, end_index):
        """更新画布上的缩略图显示"""
        # 清除画布上的所有图像
        self.preview_canvas.delete("thumbnail")
        
        # 显示可见范围内的缩略图
        for i in range(start_index, end_index):
            if i in self.thumbnail_cache:
                photo = self.thumbnail_cache[i]
                
                # 计算在画布上的位置
                x_pos = i * self.thumbnail_spacing + 10
                y_pos = 10
                
                # 在画布上创建缩略图
                canvas_id = self.preview_canvas.create_image(
                    x_pos, y_pos,
                    anchor='nw',
                    image=photo,
                    tags="thumbnail"
                )
                
                # 绑定点击事件
                self.preview_canvas.tag_bind(
                    canvas_id,
                    '<Button-1>',
                    lambda e, idx=i: self._on_thumbnail_click(idx)
                )
                
                # 如果是当前选中的图片，添加边框
                if i == self.project_manager.current_image_index:
                    self.preview_canvas.create_rectangle(
                        x_pos - 2, y_pos - 2,
                        x_pos + self.thumbnail_width + 2, y_pos + self.thumbnail_height + 2,
                        outline='red', width=2, tags="thumbnail"
                    )
                
    def _load_single_thumbnail(self, index):
        """加载单个缩略图"""
        if not self.project_manager.project_data:
            return
            
        # 修复：统一使用image_annotations获取图片列表
        image_annotations = self.project_manager.project_data.get('image_annotations', {})
        image_paths = list(image_annotations.keys())
        if index >= len(image_paths):
            return
            
        image_path = image_paths[index]
        
        def load_thumbnail():
            try:
                # 在后台线程中加载缩略图
                with Image.open(image_path) as img:
                    # 创建缩略图
                    img.thumbnail((self.thumbnail_width, self.thumbnail_height), Image.Resampling.LANCZOS)
                    
                    # 创建PhotoImage
                    photo = ImageTk.PhotoImage(img)
                    
                    # 在主线程中更新UI
                    def update_ui(photo):
                        if photo:
                            self.thumbnail_cache[index] = photo
                    
                    # 在主线程中执行UI更新
                    self.root.after(0, lambda: update_ui(photo))
                    
            except Exception as e:
                logger.warning(f"加载缩略图失败 {image_path}: {e}")
        
        # 在后台线程中加载
        threading.Thread(target=load_thumbnail, daemon=True).start()
        
    def _on_preview_canvas_configure(self, event):
        """预览画布配置改变事件 - 优化性能"""
        # 使用防抖机制，避免频繁更新
        if hasattr(self, '_configure_timer'):
            self.root.after_cancel(self._configure_timer)
        self._configure_timer = self.root.after(100, self._delayed_configure_update)
        
    def _delayed_configure_update(self):
        """延迟的配置更新"""
        self._calculate_visible_range()
        self._load_visible_thumbnails()
        
    def _on_preview_scroll(self, event=None):
        """预览滚动事件 - 优化性能"""
        # 使用防抖机制，避免滚动时频繁更新
        if hasattr(self, '_scroll_timer'):
            self.root.after_cancel(self._scroll_timer)
        self._scroll_timer = self.root.after(50, self._delayed_scroll_update)
        
    def _delayed_scroll_update(self):
        """延迟的滚动更新"""
        self._calculate_visible_range()
        self._load_visible_thumbnails()
        
    def _on_scrollbar_change(self, *args):
        """滚动条改变事件"""
        self._on_preview_scroll()
        
    def _on_thumbnail_click(self, index):
        """缩略图点击事件"""
        self._switch_to_image(index)
        
    def _scroll_to_current_image(self):
        """滚动到当前图片"""
        if not self.project_manager.project_data:
            return
            
        current_index = self.project_manager.get_current_image_index()
        if current_index < 0:
            return
            
        # 计算当前图片的位置
        x_pos = current_index * self.thumbnail_spacing
        
        # 获取画布宽度
        canvas_width = self.preview_canvas.winfo_width()
        
        # 计算滚动位置，使当前图片居中
        scroll_pos = max(0, x_pos - canvas_width // 2)
        
        # 获取总宽度
        # 修复：统一使用image_annotations获取图片数量
        image_annotations = self.project_manager.project_data.get('image_annotations', {})
        total_width = len(image_annotations) * self.thumbnail_spacing
        
        if total_width > canvas_width:
            # 计算滚动比例
            scroll_fraction = scroll_pos / (total_width - canvas_width)
            scroll_fraction = max(0, min(1, scroll_fraction))
            
            # 滚动到指定位置
            self.preview_canvas.xview_moveto(scroll_fraction)
            
    def _update_thumbnail_highlight(self):
        """更新缩略图高亮显示"""
        if not self.project_manager.project_data:
            return
            
        current_index = self.project_manager.get_current_image_index()
        
        # 清除之前的高亮
        self.preview_canvas.delete("highlight")
        
        if current_index >= 0:
            # 计算高亮框位置
            x_pos = current_index * self.thumbnail_spacing + 5
            y_pos = 5
            
            # 创建高亮框
            self.preview_canvas.create_rectangle(
                x_pos, y_pos,
                x_pos + self.thumbnail_width + 10,
                y_pos + self.thumbnail_height + 10,
                outline='red',
                width=3,
                tags="highlight"
            )
            
    def _clear_thumbnail_cache(self):
        """清空缩略图缓存"""
        # 清空缓存字典
        self.thumbnail_cache.clear()
        self.thumbnail_labels.clear()
        
        # 清空画布
        self.preview_canvas.delete("all")
        
        # 重置滚动区域
        self.preview_canvas.configure(scrollregion=(0, 0, 0, 0))
        
        # 重置变量
        self.current_preview_index = -1
        self.visible_range = (0, 0)
        
        logger.debug("缩略图缓存已清空")
        
    def _clear_ui_state(self):
        """清空UI状态"""
        # 清空列表
        self.class_listbox.delete(0, tk.END)
        self.annotation_listbox.delete(0, tk.END)
        
        # 重置变量
        self.current_class_id = 0
        
        # 清空图片信息
        self.image_info_var.set("未加载图片")
        self.image_directory_var.set("目录: 未加载")
        self.image_resolution_var.set("分辨率: -")
        
        # 清空图片画布
        if self.image_canvas:
            self.image_canvas.clear_image()
            
        # 清空模型选择
        self.model_var.set("")
        self.model_combobox['values'] = ()
        self.model_classes_label.config(text="请选择模型查看支持的类别")
        
        logger.debug("UI状态已清空")
        
    def _switch_to_image(self, index, scroll_to_center=True):
        """切换到指定图片"""
        try:
            if self.project_manager.switch_to_image(index):
                self._load_current_image(update_highlight=True)
                if scroll_to_center:
                    self._scroll_to_current_image()
                logger.debug(f"切换到图片: {index}")
        except Exception as e:
            logger.error(f"切换图片失败: {e}")
            
    def _update_image_resolution(self, image_path):
        """更新图片分辨率信息"""
        try:
            with Image.open(image_path) as img:
                width, height = img.size
                self.image_resolution_var.set(f"分辨率: {width}x{height}")
        except Exception as e:
            logger.warning(f"获取图片分辨率失败: {e}")
            self.image_resolution_var.set("分辨率: 未知")
            
    def _enable_annotation_controls(self, enabled):
        """启用/禁用标注控件"""
        # 启用/禁用类别相关控件
        state = 'normal' if enabled else 'disabled'
        
        # 这里可以添加更多需要启用/禁用的控件
        if hasattr(self, 'class_listbox'):
            self.class_listbox.config(state=state)
            
        if hasattr(self, 'annotation_listbox'):
            self.annotation_listbox.config(state=state)
            
        # 设置ImageCanvas的标注功能
        if self.image_canvas and hasattr(self.image_canvas, 'set_annotation_enabled'):
            self.image_canvas.set_annotation_enabled(enabled)
            
        logger.debug(f"标注控件状态: {'启用' if enabled else '禁用'}")
        
    def _load_current_image(self, update_highlight=True):
        """加载当前图片"""
        current_image = self.project_manager.get_current_image()
        if current_image:
            try:
                # 加载图片到画布
                self.image_canvas.load_image(current_image)
                
                # 加载标注
                annotations = self.project_manager.get_image_annotations(current_image)
                self.image_canvas.set_annotations(annotations)
                
                # 更新UI状态
                self._update_image_info()
                self._update_annotation_list()
                
                # 更新缩略图高亮
                if update_highlight:
                    self._update_thumbnail_highlight()
                    
                logger.debug(f"加载图片成功: {current_image}")
            except Exception as e:
                logger.error(f"加载图片失败: {e}")
                messagebox.showerror("错误", f"加载图片失败: {str(e)}")
        else:
            # 清空画布
            self.image_canvas.clear_image()
            self._update_image_info()
            self._update_annotation_list()
            
    # ImageCanvas回调方法
    def _on_annotation_added(self, annotation):
        """标注添加回调"""
        try:
            current_image = self.project_manager.get_current_image()
            if current_image:
                # 获取当前标注列表
                annotations = self.project_manager.get_image_annotations(current_image)
                annotations.append(annotation)
                
                # 保存标注
                self.project_manager.save_image_annotations(current_image, annotations)
                
                # 更新标注列表
                self._update_annotation_list()
                
                logger.debug("标注添加成功")
        except Exception as e:
            logger.error(f"保存标注失败: {e}")
            
    def _on_annotation_selected(self, annotation_id):
        """标注选择回调"""
        # 在标注列表中选中对应项
        if annotation_id < self.annotation_listbox.size():
            self.annotation_listbox.selection_clear(0, tk.END)
            self.annotation_listbox.selection_set(annotation_id)
            
    def _on_annotation_deleted(self, annotation_id):
        """标注删除回调"""
        try:
            current_image = self.project_manager.get_current_image()
            if current_image:
                # 获取当前标注列表
                annotations = self.project_manager.get_image_annotations(current_image)
                if annotation_id < len(annotations):
                    # 删除标注
                    del annotations[annotation_id]
                    
                    # 保存标注
                    self.project_manager.save_image_annotations(current_image, annotations)
                    
                    # 更新标注列表
                    self._update_annotation_list()
                    
                    logger.debug(f"标注删除成功: {annotation_id}")
        except Exception as e:
            logger.error(f"删除标注失败: {e}")
            
    def _on_annotation_modified(self, annotation_id):
        """标注修改回调"""
        try:
            current_image = self.project_manager.get_current_image()
            if current_image:
                # 获取修改后的标注
                modified_annotation = self.image_canvas.get_annotation(annotation_id)
                
                # 获取当前标注列表
                annotations = self.project_manager.get_image_annotations(current_image)
                if annotation_id < len(annotations):
                    # 更新标注
                    annotations[annotation_id] = modified_annotation
                    
                    # 保存标注
                    self.project_manager.save_image_annotations(current_image, annotations)
                    
                    logger.debug(f"标注修改成功: {annotation_id}")
        except Exception as e:
            logger.error(f"修改标注失败: {e}")
            
    def on_closing(self):
        """窗口关闭事件处理"""
        try:
            # 检查是否有未保存的更改
            if hasattr(self.project_manager, 'is_modified') and self.project_manager.is_modified:
                result = messagebox.askyesnocancel("保存项目", "项目已修改，是否保存？")
                if result is True:  # 保存
                    self.save_project()
                elif result is None:  # 取消关闭
                    return
                # result is False 表示不保存，继续关闭
            
            # 保存配置
            try:
                self.config_manager.save_config()
                logger.info("配置保存成功")
            except Exception as e:
                logger.warning(f"保存配置失败: {e}")
            
            # 关闭项目
            if hasattr(self.project_manager, 'close_project'):
                self.project_manager.close_project()
                
            # 销毁窗口
            self.root.destroy()
            logger.info("应用程序正常关闭")
            
        except Exception as e:
            logger.error(f"关闭应用程序时出错: {e}")
            # 强制关闭
            self.root.destroy()
            
    def run(self):
        """运行应用程序"""
        # 设置关闭事件处理
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # 启动主循环
        self.root.mainloop()
        
    # YOLO相关方法
    def _check_yolo_model(self):
        """检查YOLO模型"""
        if not self.yolo_settings.get('model_path'):
            result = messagebox.askyesno(
                "未配置模型",
                "未配置YOLO模型，是否现在配置？"
            )
            if result:
                self.show_settings()
                return bool(self.yolo_settings.get('model_path'))
            return False
            
        model_path = self.yolo_settings['model_path']
        if not os.path.exists(model_path):
            messagebox.showerror("错误", f"YOLO模型文件不存在: {model_path}")
            return False
            
        return True
        
    def _run_yolo_inference(self, image_path):
        """运行YOLO推理"""
        try:
            if not self.yolo_inference:
                self.yolo_inference = YOLOInference(
                    model_path=self.yolo_settings['model_path'],
                    conf_threshold=self.yolo_settings.get('conf_threshold', 0.5),
                    nms_threshold=self.yolo_settings.get('nms_threshold', 0.4)
                )
                
            # 获取项目类别
            project_classes = []
            if self.project_manager.project:
                classes = self.project_manager.get_classes()
                project_classes = [cls['name'] for cls in classes]
            
            # 运行推理
            with Image.open(image_path) as img:
                results = self.yolo_inference.predict(
                    img, 
                    project_classes=project_classes
                )
            
            # 转换结果格式
            formatted_results = []
            for result in results:
                bbox = result['bbox']  # [x1, y1, x2, y2]
                formatted_result = {
                    'class_id': result['class_id'],
                    'bbox': {
                        'x': int(bbox[0]),
                        'y': int(bbox[1]),
                        'width': int(bbox[2] - bbox[0]),
                        'height': int(bbox[3] - bbox[1])
                    },
                    'confidence': result['confidence'],
                    'class_name': result['class_name']
                }
                formatted_results.append(formatted_result)
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"YOLO推理失败: {e}")
            messagebox.showerror("错误", f"YOLO推理失败: {str(e)}")
            return []
            
    def _show_annotation_results(self, results):
        """显示标注结果供用户选择"""
        if not results:
            messagebox.showinfo("信息", "未检测到任何目标")
            return
            
        current_image = self.project_manager.get_current_image()
        if not current_image:
            return
            
        # 转换为标注格式
        annotations = []
        for result in results:
            annotation = {
                'bbox': result['bbox'],
                'class_id': result['class_id'],
                'confidence': result['confidence'],
                'annotation_id': len(annotations)
            }
            annotations.append(annotation)
            
        # 添加到现有标注
        existing_annotations = self.project_manager.get_image_annotations(current_image)
        existing_annotations.extend(annotations)
        
        # 保存标注
        self.project_manager.save_image_annotations(current_image, existing_annotations)
        
        # 更新显示
        self.image_canvas.set_annotations(existing_annotations)
        self._update_annotation_list()
        
        messagebox.showinfo("完成", f"添加了 {len(annotations)} 个标注")
        
    def _run_batch_annotation(self):
        """运行批量自动标注"""
        if not self.project_manager.project:
            return
            
        image_paths = list(self.project_manager.project.image_annotations.keys())
        if not image_paths:
            messagebox.showwarning("警告", "没有图片可以标注")
            return
            
        # 创建进度窗口
        progress_window = self._create_progress_window("自动标注进度", len(image_paths))
        
        def run_annotation():
            try:
                processed_count = 0
                for i, image_path in enumerate(image_paths):
                    # 更新进度
                    self._update_progress(progress_window, i, f"正在处理: {os.path.basename(image_path)}")
                    
                    # 运行推理
                    results = self._run_yolo_inference(image_path)
                    if results:
                        # 转换为标注格式
                        annotations = []
                        for result in results:
                            annotation = {
                                'bbox': result['bbox'],
                                'class_id': result['class_id'],
                                'confidence': result['confidence'],
                                'annotation_id': len(annotations)
                            }
                            annotations.append(annotation)
                            
                        # 保存标注
                        self.project_manager.save_image_annotations(image_path, annotations)
                        processed_count += 1
                        
                    # 短暂延迟，避免界面卡顿
                    time.sleep(0.01)
                    
                # 完成
                self._update_progress(progress_window, len(image_paths), "完成")
                
                # 更新当前图片显示
                self.root.after(0, lambda: [
                    self._load_current_image(),
                    messagebox.showinfo("完成", f"自动标注完成，处理了 {len(image_paths)} 张图片，成功标注 {processed_count} 张")
                ])
                
            except Exception as e:
                logger.error(f"批量标注失败: {e}")
                self.root.after(0, lambda: messagebox.showerror("错误", f"批量标注失败: {str(e)}"))
            finally:
                # 关闭进度窗口
                self.root.after(0, progress_window.destroy)
                
        # 在后台线程中运行
        threading.Thread(target=run_annotation, daemon=True).start()
        
    def _create_progress_window(self, title, total_count):
        """创建进度窗口"""
        progress_window = tk.Toplevel(self.root)
        progress_window.title(title)
        progress_window.geometry("400x150")
        progress_window.resizable(False, False)
        progress_window.transient(self.root)
        progress_window.grab_set()
        
        # 居中显示
        progress_window.geometry("+%d+%d" % (
            self.root.winfo_rootx() + 100,
            self.root.winfo_rooty() + 100
        ))
        
        # 创建界面
        main_frame = ttk.Frame(progress_window, padding=20)
        main_frame.pack(fill='both', expand=True)
        
        # 标题
        title_label = ttk.Label(main_frame, text=title, font=('TkDefaultFont', 12, 'bold'))
        title_label.pack(pady=(0, 10))
        
        # 进度条
        progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(
            main_frame,
            variable=progress_var,
            maximum=total_count,
            length=300
        )
        progress_bar.pack(pady=(0, 10))
        
        # 状态文本
        status_var = tk.StringVar(value="准备中...")
        status_label = ttk.Label(main_frame, textvariable=status_var)
        status_label.pack()
        
        # 进度文本
        progress_text_var = tk.StringVar(value="0 / 0")
        progress_text_label = ttk.Label(main_frame, textvariable=progress_text_var)
        progress_text_label.pack(pady=(5, 0))
        
        # 保存变量引用
        progress_window.progress_var = progress_var
        progress_window.status_var = status_var
        progress_window.progress_text_var = progress_text_var
        progress_window.total_count = total_count
        
        return progress_window
        
    def _update_progress(self, progress_window, current, text=""):
        """更新进度"""
        def update():
            try:
                progress_window.progress_var.set(current)
                progress_window.progress_text_var.set(f"{current} / {progress_window.total_count}")
                if text:
                    progress_window.status_var.set(text)
                progress_window.update()
            except:
                pass  # 窗口可能已关闭
                
        self.root.after(0, update)
        
    # 模型管理方法
    def on_model_selected(self, event):
        """模型选择事件"""
        selected_model = self.model_var.get()
        if selected_model:
            # 获取模型ID
            model_id = self._get_model_id_by_name(selected_model)
            if model_id:
                # 保存项目级的当前选择
                self.project_manager.set_selected_model(model_id)
                self._update_model_classes_display(model_id)
                logger.debug(f"选择模型: {selected_model}")
                
    def _update_model_classes_display(self, model_id: str):
        """更新模型类别显示（项目级）"""
        try:
            models = self.project_manager.get_available_models()
            model_info = models.get(model_id)
            
            if model_info:
                # 获取模型支持的类别
                model_classes = model_info.get('model_classes', model_info.get('default_classes', []))
                
                if model_classes:
                    # 格式化类别文本
                    class_names = []
                    for class_info in model_classes:
                        if isinstance(class_info, dict):
                            class_names.append(class_info.get('name', '未知'))
                        else:
                            class_names.append(str(class_info))
                    
                    # 限制显示的类别数量
                    if len(class_names) > 10:
                        display_text = f"支持 {len(class_names)} 个类别：\n" + "、".join(class_names[:8]) + f"\n等 {len(class_names)} 个类别"
                    else:
                        display_text = f"支持 {len(class_names)} 个类别：\n" + "、".join(class_names)
                    
                    self.model_classes_label.config(text=display_text)
                else:
                    self.model_classes_label.config(text="该模型未配置类别信息")
            else:
                self.model_classes_label.config(text="模型信息不存在")
                
        except Exception as e:
            logger.error(f"更新模型类别显示失败: {e}")
            self.model_classes_label.config(text="获取模型类别信息失败")
            
    def add_model(self):
        """添加模型"""
        model_path = filedialog.askopenfilename(
            title="选择YOLO模型文件",
            filetypes=[
                ("YOLO模型", "*.pt"),
                ("所有文件", "*.*")
            ]
        )
        
        if model_path:
            self._show_model_config_dialog(model_path)
            
    def delete_model(self):
        """删除模型"""
        selected_model = self.model_var.get()
        if not selected_model:
            messagebox.showwarning("警告", "请先选择要删除的模型")
            return
        
        # 确认删除
        result = messagebox.askyesno(
            "确认删除",
            f"确定要删除模型 '{selected_model}' 吗？"
        )
        
        if result:
            try:
                model_id = self._get_model_id_by_name(selected_model)
                if model_id:
                    # 使用项目管理器删除模型（项目级）
                    self.project_manager.remove_model(model_id)
                    self._update_model_list()
                    messagebox.showinfo("成功", "模型删除成功")
                    logger.info(f"删除模型成功: {selected_model}")
            except Exception as e:
                logger.error(f"删除模型失败: {e}")
                messagebox.showerror("错误", f"删除模型失败: {str(e)}")
                
    def show_model_settings(self):
        """显示模型设置"""
        selected_model = self.model_var.get()
        if not selected_model:
            messagebox.showwarning("警告", "请先选择要设置的模型")
            return
        
        model_id = self._get_model_id_by_name(selected_model)
        if model_id:
            # 从项目管理器获取模型配置（项目级）
            models = self.project_manager.get_available_models()
            model_info = models.get(model_id)
            if model_info:
                self._show_model_config_dialog(
                    model_info.get('path'),
                    model_id,
                    is_edit_mode=True
                )
                
    def _show_model_config_dialog(self, model_path=None, model_id=None, is_edit_mode=False):
        """显示模型配置对话框"""
        # 创建对话框
        dialog = tk.Toplevel(self.root)
        dialog.title("模型配置" if not is_edit_mode else "编辑模型")
        dialog.geometry("500x600")
        dialog.resizable(True, True)
        dialog.transient(self.root)
        dialog.grab_set()
        
        # 居中显示
        dialog.geometry("+%d+%d" % (
            self.root.winfo_rootx() + 50,
            self.root.winfo_rooty() + 50
        ))
        
        # 创建主框架
        main_frame = ttk.Frame(dialog, padding=10)
        main_frame.pack(fill='both', expand=True)
        
        # 模型信息
        info_frame = ttk.LabelFrame(main_frame, text="模型信息", padding=10)
        info_frame.pack(fill='x', pady=(0, 10))
        
        # 模型名称
        ttk.Label(info_frame, text="模型名称:").pack(anchor='w')
        model_name_var = tk.StringVar()
        model_name_entry = ttk.Entry(info_frame, textvariable=model_name_var)
        model_name_entry.pack(fill='x', pady=(5, 10))
        
        # 模型路径
        ttk.Label(info_frame, text="模型路径:").pack(anchor='w')
        model_path_var = tk.StringVar(value=model_path or "")
        
        # 路径输入框和浏览按钮
        path_frame = ttk.Frame(info_frame)
        path_frame.pack(fill='x', pady=(5, 0))
        
        model_path_entry = ttk.Entry(path_frame, textvariable=model_path_var, state='readonly')
        model_path_entry.pack(side='left', fill='x', expand=True, padx=(0, 5))
        
        def browse_model_file():
            """浏览模型文件"""
            file_path = filedialog.askopenfilename(
                title="选择YOLO模型文件",
                filetypes=[
                    ("YOLO模型文件", "*.pt *.onnx *.engine"),
                    ("PyTorch模型", "*.pt"),
                    ("ONNX模型", "*.onnx"),
                    ("TensorRT模型", "*.engine"),
                    ("所有文件", "*.*")
                ],
                parent=dialog
            )
            if file_path:
                model_path_var.set(file_path)
        
        ttk.Button(path_frame, text="浏览...", command=browse_model_file).pack(side='right')
        
        # 类别管理
        class_frame = ttk.LabelFrame(main_frame, text="类别管理", padding=10)
        class_frame.pack(fill='both', expand=True, pady=(0, 10))
        
        # 类别输入
        input_frame = ttk.Frame(class_frame)
        input_frame.pack(fill='x', pady=(0, 5))
        
        ttk.Label(input_frame, text="类别名称:").pack(side='left')
        class_name_var = tk.StringVar()
        class_entry = ttk.Entry(input_frame, textvariable=class_name_var)
        class_entry.pack(side='left', padx=(5, 5), fill='x', expand=True)
        
        # 类别列表
        list_frame = ttk.Frame(class_frame)
        list_frame.pack(fill='both', expand=True)
        
        class_listbox = tk.Listbox(list_frame, selectmode='single')
        class_scrollbar = ttk.Scrollbar(list_frame, orient='vertical', command=class_listbox.yview)
        class_listbox.configure(yscrollcommand=class_scrollbar.set)
        
        class_listbox.pack(side='left', fill='both', expand=True)
        class_scrollbar.pack(side='right', fill='y')
        
        # 类别操作按钮
        class_btn_frame = ttk.Frame(class_frame)
        class_btn_frame.pack(fill='x', pady=(5, 0))
        
        def add_class_to_list():
            class_name = class_name_var.get().strip()
            if class_name:
                class_listbox.insert(tk.END, class_name)
                class_name_var.set("")
                class_entry.focus()
                
        def remove_class_from_list():
            selection = class_listbox.curselection()
            if selection:
                class_listbox.delete(selection[0])
                
        ttk.Button(class_btn_frame, text="添加类别", command=add_class_to_list).pack(side='left', padx=(0, 5))
        ttk.Button(class_btn_frame, text="删除类别", command=remove_class_from_list).pack(side='left')
        
        # 绑定回车键添加类别
        class_entry.bind('<Return>', lambda e: add_class_to_list())
        
        # 如果是编辑模式，加载现有类别（项目级）
        if is_edit_mode and model_id:
            models = self.project_manager.get_available_models()
            model_info = models.get(model_id, {})
            
            # 设置模型名称
            model_name_var.set(model_info.get('name', ''))
            
            # 加载类别
            model_classes = model_info.get('model_classes', model_info.get('default_classes', []))
            logger.debug(f"编辑模式加载类别: {model_classes}")
            for class_info in model_classes:
                if isinstance(class_info, dict):
                    class_listbox.insert(tk.END, class_info.get('name', ''))
                else:
                    class_listbox.insert(tk.END, str(class_info))
        
        # 按钮区域
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill='x', pady=(10, 0))
        
        def on_ok():
            model_name = model_name_var.get().strip()
            model_path_value = model_path_var.get().strip()
            
            if not model_name:
                messagebox.showerror("错误", "请输入模型名称", parent=dialog)
                return
                
            if not model_path_value:
                messagebox.showerror("错误", "请选择模型文件", parent=dialog)
                return
                
            # 收集类别
            classes = []
            for i in range(class_listbox.size()):
                class_name = class_listbox.get(i)
                classes.append({
                    'id': i,
                    'name': class_name,
                    'color': f'#{hash(class_name) % 0xFFFFFF:06x}'  # 根据名称生成颜色
                })
                
            try:
                # 统一拷贝逻辑：如有项目目录，拷贝到项目models目录
                final_model_path = model_path_value
                if self.project_manager.project_path:
                    models_dir = self.project_manager.project_path / "models"
                    models_dir.mkdir(exist_ok=True)

                    source_path = Path(model_path_value)
                    if source_path.exists():
                        target_path = models_dir / source_path.name
                        try:
                            import shutil
                            shutil.copy2(source_path, target_path)
                            final_model_path = str(target_path)
                            logger.info(f"模型文件已拷贝到项目目录: {target_path}")
                        except Exception as e:
                            logger.warning(f"拷贝模型文件失败，使用原路径: {e}")
                            final_model_path = model_path_value

                if is_edit_mode and model_id:
                    # 先移除旧模型，再按新内容添加（项目级）
                    self.project_manager.remove_model(model_id)
                    self.project_manager.add_model(model_name, {
                        'name': model_name,
                        'path': final_model_path,
                        'model_classes': classes
                    })
                    logger.info(f"更新模型成功: {model_name}")
                else:
                    # 添加新模型（项目级）
                    self.project_manager.add_model(model_name, {
                        'name': model_name,
                        'path': final_model_path,
                        'model_classes': classes
                    })
                    logger.info(f"添加模型成功: {model_name}")
                
                # 更新模型列表
                self._update_model_list()
                
                # 关闭对话框
                dialog.destroy()
                
                messagebox.showinfo("成功", f"模型{'更新' if is_edit_mode else '添加'}成功")
                
            except Exception as e:
                logger.error(f"保存模型配置失败: {e}")
                messagebox.showerror("错误", f"保存模型配置失败: {str(e)}", parent=dialog)
                
        def on_cancel():
            dialog.destroy()
            
        ttk.Button(button_frame, text="取消", command=on_cancel).pack(side='right', padx=(5, 0))
        ttk.Button(button_frame, text="确定", command=on_ok).pack(side='right')
        
        # 设置焦点
        model_name_entry.focus()
        
    def _get_model_id_by_name(self, model_name: str) -> Optional[str]:
        """根据模型名称获取模型ID（项目级）"""
        try:
            models = self.project_manager.get_available_models()
            for model_id, model_info in models.items():
                if model_info.get('name') == model_name:
                    return model_id
            return None
        except Exception as e:
            logger.error(f"获取模型ID失败: {e}")
            return None
            
    def _get_model_name_by_id(self, model_id: str) -> Optional[str]:
        """根据模型ID获取模型名称（项目级）"""
        try:
            models = self.project_manager.get_available_models()
            model_info = models.get(model_id)
            return model_info.get('name') if model_info else None
        except Exception as e:
            logger.error(f"获取模型名称失败: {e}")
            return None
            
    def _update_model_list(self):
        """更新模型列表（项目级）"""
        try:
            models = self.project_manager.get_available_models()
            if not models:
                model_names = []
            else:
                model_names = [info.get('name', f'模型{mid}') for mid, info in models.items()]

            # 更新下拉框
            self.model_combobox['values'] = model_names

            # 根据项目级选中模型更新显示
            selected_model_id = self.project_manager.get_selected_model()
            if selected_model_id and selected_model_id in models:
                display_name = self._get_model_name_by_id(selected_model_id)
                if display_name in model_names:
                    self.model_var.set(display_name)
                    self._update_model_classes_display(selected_model_id)
                else:
                    self.model_var.set("")
                    self.model_classes_label.config(text="请选择模型查看支持的类别")
            else:
                # 当前未选择或选择无效
                self.model_var.set("")
                self.model_classes_label.config(text="请选择模型查看支持的类别")

            logger.debug(f"模型列表更新完成，共 {len(model_names)} 个模型")
        except Exception as e:
            logger.error(f"更新模型列表失败: {e}")
            self.model_combobox['values'] = ()
            self.model_var.set("")
            self.model_classes_label.config(text="请选择模型查看支持的类别")

    def toggle_error_mining_mode(self):
        """切换错误挖掘模式"""
        try:
            self.error_mining_mode = not self.error_mining_mode
            
            if self.error_mining_mode:
                # 进入错误挖掘模式
                self.error_mining_btn.config(text="退出错误挖掘")
                logger.info("进入错误挖掘模式")
                
                # 检查是否有选择的模型
                if not self.model_var.get():
                    messagebox.showwarning("警告", "请先选择一个模型进行错误挖掘")
                    self.error_mining_mode = False
                    self.error_mining_btn.config(text="错误挖掘")
                    return
                
                # 开始错误挖掘
                self._start_error_mining()
            else:
                # 退出错误挖掘模式
                self.error_mining_btn.config(text="错误挖掘")
                logger.info("退出错误挖掘模式")
                self._exit_error_mining()
                
        except Exception as e:
            logger.error(f"切换错误挖掘模式失败: {e}")
            messagebox.showerror("错误", f"切换错误挖掘模式失败: {e}")

    def _start_error_mining(self):
        """开始错误挖掘"""
        try:
            if not self.project_manager.is_project_open():
                messagebox.showwarning("警告", "请先打开一个项目")
                return
            
            # 获取当前选择的模型
            model_name = self.model_var.get()
            model_id = self._get_model_id_by_name(model_name)
            if not model_id:
                messagebox.showerror("错误", "无法找到选择的模型")
                return
            
            # 获取模型配置
            model_config = self.project_manager.get_model_config(model_id)
            if not model_config:
                messagebox.showerror("错误", "无法获取模型配置")
                return
            
            # 获取模型文件路径
            model_path = self.project_manager.get_model_file_path(model_id)
            if not model_path or not os.path.exists(model_path):
                messagebox.showerror("错误", "模型文件不存在")
                return
            
            # 运行错误挖掘算法
            self._run_error_mining_analysis(model_path, model_config)
            
        except Exception as e:
            logger.error(f"开始错误挖掘失败: {e}")
            messagebox.showerror("错误", f"开始错误挖掘失败: {e}")

    def _exit_error_mining(self):
        """退出错误挖掘模式"""
        try:
            # 清除错误挖掘结果显示
            if hasattr(self, 'error_mining_results'):
                delattr(self, 'error_mining_results')
            
            # 恢复正常的图片列表显示
            self._update_image_preview()
            
        except Exception as e:
            logger.error(f"退出错误挖掘模式失败: {e}")

    def _run_error_mining_analysis(self, model_path: str, model_config: Dict[str, Any]):
        """运行错误挖掘分析"""
        try:
            # 创建进度窗口
            total_images = self.project_manager.get_total_images()
            if total_images == 0:
                messagebox.showinfo("信息", "项目中没有图片")
                return
            
            progress_window = self._create_progress_window("错误挖掘分析", total_images)
            
            # 初始化YOLO推理引擎
            yolo_inference = YOLOInference()
            if not yolo_inference.load_model(model_path):
                messagebox.showerror("错误", "加载模型失败")
                progress_window.destroy()
                return
            
            # 设置推理参数
            conf_threshold = model_config.get('conf_threshold', 0.5)
            nms_threshold = model_config.get('nms_threshold', 0.4)
            yolo_inference.update_settings(conf_threshold, nms_threshold)
            
            # 获取项目类别
            project_classes = [cls['name'] for cls in self.project_manager.get_classes()]
            
            # 错误挖掘结果
            error_mining_results = {
                'false_negatives': [],  # 假阴性：标注了但模型没检测到
                'false_positives': [],  # 假阳性：模型检测到但没有标注
                'inaccurate_localizations': []  # 定位不准：检测框与标注框重叠度低
            }
            
            # 遍历所有图片进行分析
            for i in range(total_images):
                try:
                    # 更新进度
                    self._update_progress(progress_window, i + 1, f"分析图片 {i + 1}/{total_images}")
                    
                    # 切换到当前图片
                    self.project_manager.switch_to_image(i)
                    current_image = self.project_manager.get_current_image()
                    if not current_image:
                        continue
                    
                    # 获取图片标注
                    annotations = self.project_manager.get_image_annotations(current_image)
                    
                    # 运行模型推理
                    image = Image.open(current_image)
                    predictions = yolo_inference.predict(image, project_classes)
                    
                    # 分析错误类型
                    image_errors = self._analyze_prediction_errors(
                        current_image, annotations, predictions, conf_threshold
                    )
                    
                    # 收集错误结果
                    if image_errors['false_negatives']:
                        error_mining_results['false_negatives'].append({
                            'image_path': current_image,
                            'errors': image_errors['false_negatives']
                        })
                    
                    if image_errors['false_positives']:
                        error_mining_results['false_positives'].append({
                            'image_path': current_image,
                            'errors': image_errors['false_positives']
                        })
                    
                    if image_errors['inaccurate_localizations']:
                        error_mining_results['inaccurate_localizations'].append({
                            'image_path': current_image,
                            'errors': image_errors['inaccurate_localizations']
                        })
                    
                except Exception as e:
                    logger.error(f"分析图片 {current_image} 时出错: {e}")
                    continue
            
            # 关闭进度窗口
            progress_window.destroy()
            
            # 保存错误挖掘结果
            self.error_mining_results = error_mining_results
            
            # 显示错误挖掘结果
            self._show_error_mining_results(error_mining_results)
            
        except Exception as e:
            logger.error(f"错误挖掘分析失败: {e}")
            messagebox.showerror("错误", f"错误挖掘分析失败: {e}")
            if 'progress_window' in locals():
                progress_window.destroy()

    def _analyze_prediction_errors(self, image_path: str, annotations: List[Dict], 
                                 predictions: List[Dict], conf_threshold: float = 0.5) -> Dict[str, List]:
        """分析预测错误"""
        try:
            errors = {
                'false_negatives': [],
                'false_positives': [],
                'inaccurate_localizations': []
            }
            
            # IoU阈值用于判断定位准确性
            iou_threshold = 0.5
            
            # 将预测结果转换为便于比较的格式
            pred_boxes = []
            for pred in predictions:
                pred_boxes.append({
                    'bbox': pred['bbox'],
                    'class_id': pred['class_id'],
                    'confidence': pred['confidence'],
                    'matched': False
                })
            
            # 将标注转换为便于比较的格式
            ann_boxes = []
            for ann in annotations:
                ann_boxes.append({
                    'bbox': ann['bbox'],
                    'class_id': ann['class_id'],
                    'matched': False
                })
            
            # 1. 检查假阴性（标注了但模型没检测到）
            for ann in ann_boxes:
                best_iou = 0
                best_match = None
                
                for pred in pred_boxes:
                    if pred['class_id'] == ann['class_id'] and pred['confidence'] >= conf_threshold:
                        iou = self._calculate_iou(ann['bbox'], pred['bbox'])
                        if iou > best_iou:
                            best_iou = iou
                            best_match = pred
                
                if best_iou < iou_threshold:
                    # 假阴性：标注存在但没有足够好的预测匹配
                    errors['false_negatives'].append({
                        'annotation': ann,
                        'best_prediction': best_match,
                        'iou': best_iou
                    })
                else:
                    # 标记为已匹配
                    ann['matched'] = True
                    if best_match:
                        best_match['matched'] = True
            
            # 2. 检查假阳性（模型检测到但没有标注）
            for pred in pred_boxes:
                if not pred['matched'] and pred['confidence'] >= conf_threshold:
                    errors['false_positives'].append({
                        'prediction': pred
                    })
            
            # 3. 检查定位不准（有匹配但IoU较低）
            for ann in ann_boxes:
                if ann['matched']:
                    for pred in pred_boxes:
                        if (pred['matched'] and pred['class_id'] == ann['class_id'] and 
                            pred['confidence'] >= conf_threshold):
                            iou = self._calculate_iou(ann['bbox'], pred['bbox'])
                            if 0.3 <= iou < iou_threshold:  # IoU在0.3-0.5之间认为是定位不准
                                errors['inaccurate_localizations'].append({
                                    'annotation': ann,
                                    'prediction': pred,
                                    'iou': iou
                                })
            
            return errors
            
        except Exception as e:
            logger.error(f"分析预测错误失败: {e}")
            return {'false_negatives': [], 'false_positives': [], 'inaccurate_localizations': []}

    def _calculate_iou(self, bbox1: Dict, bbox2: Dict) -> float:
        """计算两个边界框的IoU"""
        try:
            # 获取边界框坐标
            x1_1, y1_1 = bbox1['x'], bbox1['y']
            x2_1, y2_1 = x1_1 + bbox1['width'], y1_1 + bbox1['height']
            
            x1_2, y1_2 = bbox2['x'], bbox2['y']
            x2_2, y2_2 = x1_2 + bbox2['width'], y1_2 + bbox2['height']
            
            # 计算交集
            x1_inter = max(x1_1, x1_2)
            y1_inter = max(y1_1, y1_2)
            x2_inter = min(x2_1, x2_2)
            y2_inter = min(y2_1, y2_2)
            
            if x2_inter <= x1_inter or y2_inter <= y1_inter:
                return 0.0
            
            # 交集面积
            inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
            
            # 并集面积
            area1 = bbox1['width'] * bbox1['height']
            area2 = bbox2['width'] * bbox2['height']
            union_area = area1 + area2 - inter_area
            
            if union_area == 0:
                return 0.0
            
            return inter_area / union_area
            
        except Exception as e:
            logger.error(f"计算IoU失败: {e}")
            return 0.0

    def _show_error_mining_results(self, results: Dict[str, List]):
        """显示错误挖掘结果"""
        try:
            # 统计错误数量
            fn_count = len(results['false_negatives'])
            fp_count = len(results['false_positives'])
            il_count = len(results['inaccurate_localizations'])
            
            total_errors = fn_count + fp_count + il_count
            
            if total_errors == 0:
                messagebox.showinfo("错误挖掘结果", "恭喜！没有发现明显的标注错误。")
                return
            
            # 创建结果显示窗口
            result_window = tk.Toplevel(self.root)
            result_window.title("错误挖掘结果")
            result_window.geometry("800x600")
            result_window.transient(self.root)
            result_window.grab_set()
            
            # 创建主框架
            main_frame = ttk.Frame(result_window)
            main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            
            # 结果摘要
            summary_frame = ttk.LabelFrame(main_frame, text="错误统计", padding=10)
            summary_frame.pack(fill=tk.X, pady=(0, 10))
            
            ttk.Label(summary_frame, text=f"假阴性（漏检）: {fn_count} 个图片", 
                     font=('Arial', 10)).pack(anchor=tk.W)
            ttk.Label(summary_frame, text=f"假阳性（误检）: {fp_count} 个图片", 
                     font=('Arial', 10)).pack(anchor=tk.W)
            ttk.Label(summary_frame, text=f"定位不准: {il_count} 个图片", 
                     font=('Arial', 10)).pack(anchor=tk.W)
            ttk.Label(summary_frame, text=f"总计问题图片: {total_errors} 个", 
                     font=('Arial', 10, 'bold')).pack(anchor=tk.W)
            
            # 创建选项卡
            notebook = ttk.Notebook(main_frame)
            notebook.pack(fill=tk.BOTH, expand=True)
            
            # 假阴性选项卡
            if fn_count > 0:
                fn_frame = ttk.Frame(notebook)
                notebook.add(fn_frame, text=f"假阴性 ({fn_count})")
                self._create_error_list(fn_frame, results['false_negatives'], "假阴性")
            
            # 假阳性选项卡
            if fp_count > 0:
                fp_frame = ttk.Frame(notebook)
                notebook.add(fp_frame, text=f"假阳性 ({fp_count})")
                self._create_error_list(fp_frame, results['false_positives'], "假阳性")
            
            # 定位不准选项卡
            if il_count > 0:
                il_frame = ttk.Frame(notebook)
                notebook.add(il_frame, text=f"定位不准 ({il_count})")
                self._create_error_list(il_frame, results['inaccurate_localizations'], "定位不准")
            
            # 按钮框架
            button_frame = ttk.Frame(main_frame)
            button_frame.pack(fill=tk.X, pady=(10, 0))
            
            ttk.Button(button_frame, text="导出结果", 
                      command=lambda: self._export_error_mining_results(results)).pack(side=tk.LEFT, padx=(0, 10))
            ttk.Button(button_frame, text="关闭", 
                      command=result_window.destroy).pack(side=tk.RIGHT)
            
        except Exception as e:
            logger.error(f"显示错误挖掘结果失败: {e}")
            messagebox.showerror("错误", f"显示错误挖掘结果失败: {e}")

    def _create_error_list(self, parent: ttk.Frame, error_data: List[Dict], error_type: str):
        """创建错误列表"""
        try:
            # 创建列表框架
            list_frame = ttk.Frame(parent)
            list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            
            # 创建树形视图
            columns = ('图片', '详情')
            tree = ttk.Treeview(list_frame, columns=columns, show='headings', height=15)
            
            # 设置列标题
            tree.heading('图片', text='图片文件')
            tree.heading('详情', text='错误详情')
            
            # 设置列宽
            tree.column('图片', width=300)
            tree.column('详情', width=400)
            
            # 添加滚动条
            scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=tree.yview)
            tree.configure(yscrollcommand=scrollbar.set)
            
            # 布局
            tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            
            # 填充数据
            for item in error_data:
                image_path = item['image_path']
                filename = os.path.basename(image_path)
                
                if error_type == "假阴性":
                    detail = f"漏检 {len(item['errors'])} 个目标"
                elif error_type == "假阳性":
                    detail = f"误检 {len(item['errors'])} 个目标"
                else:  # 定位不准
                    detail = f"定位不准 {len(item['errors'])} 个目标"
                
                tree.insert('', tk.END, values=(filename, detail))
            
            # 双击事件：跳转到对应图片
            def on_double_click(event):
                selection = tree.selection()
                if selection:
                    item = tree.item(selection[0])
                    filename = item['values'][0]
                    # 找到对应的图片并跳转
                    for i in range(self.project_manager.get_total_images()):
                        self.project_manager.switch_to_image(i)
                        current_image = self.project_manager.get_current_image()
                        if current_image and os.path.basename(current_image) == filename:
                            self._switch_to_image(i)
                            break
            
            tree.bind('<Double-1>', on_double_click)
            
        except Exception as e:
            logger.error(f"创建错误列表失败: {e}")

    def _export_error_mining_results(self, results: Dict[str, List]):
        """导出错误挖掘结果"""
        try:
            # 选择保存文件
            file_path = filedialog.asksaveasfilename(
                title="导出错误挖掘结果",
                defaultextension=".json",
                filetypes=[("JSON文件", "*.json"), ("所有文件", "*.*")]
            )
            
            if not file_path:
                return
            
            # 准备导出数据
            export_data = {
                'timestamp': datetime.now().isoformat(),
                'project_path': self.project_manager.project_path if self.project_manager.project_path else "",
                'model_name': self.model_var.get(),
                'summary': {
                    'false_negatives_count': len(results['false_negatives']),
                    'false_positives_count': len(results['false_positives']),
                    'inaccurate_localizations_count': len(results['inaccurate_localizations']),
                    'total_errors': len(results['false_negatives']) + len(results['false_positives']) + len(results['inaccurate_localizations'])
                },
                'details': results
            }
            
            # 保存到文件
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, ensure_ascii=False, indent=2)
            
            messagebox.showinfo("成功", f"错误挖掘结果已导出到: {file_path}")
            
        except Exception as e:
            logger.error(f"导出错误挖掘结果失败: {e}")
            messagebox.showerror("错误", f"导出错误挖掘结果失败: {e}")

    @staticmethod
    def get_display_filename(file_path: str, max_length: int = 30, keep_prefix: int = 10, keep_suffix: int = 8) -> str:
        """获取用于显示的文件名（自动缩写过长的名称）"""
        filename = os.path.basename(file_path)
        if len(filename) <= max_length: 
            return filename
        
        name_part, ext_part = os.path.splitext(filename)
        if len(ext_part) >= max_length - 3: 
            return filename
        
        available_length = max_length - len(ext_part) - 3
        if available_length < keep_prefix + keep_suffix: 
            return filename
        
        actual_prefix = min(keep_prefix, len(name_part) // 2)
        actual_suffix = min(keep_suffix, available_length - actual_prefix)
        if len(name_part) <= available_length: 
            return filename
        
        prefix = name_part[:actual_prefix]
        suffix = name_part[-actual_suffix:] if actual_suffix > 0 else ""
        return f"{prefix}...{suffix}{ext_part}"

class ProjectManager:
    """项目管理器"""
    
    def __init__(self):
        self.project = None
        self.project_data = {}
        self.current_image_index = -1
        self.is_modified = False
        
        # 模型管理相关属性
        self.project_path = None
        self.models_dir = None
        self.config_file = None
        self.template_config_file = Path(__file__).parent / "config.json"
        self.config_data = {}
        self.available_models = {}
        self.selected_model = None
        
    def create_project(self, project_dir: str):
        """创建新项目"""
        project_name = os.path.basename(project_dir)
        project_file = os.path.join(project_dir, f"{project_name}.json")
        
        self.project = AnnotationProject(project_name, project_file)
        self.project_data = self.project.to_dict()
        self.current_image_index = -1
        self.is_modified = False
        
        # 初始化模型管理（不创建额外配置文件）
        self._init_model_management_simple(project_dir)
        
        # 保存项目文件（包含所有配置信息）
        self.save_project()
        
    def load_project(self, project_file: str):
        """加载项目"""
        self.project = AnnotationProject.load_from_file(project_file)
        # 纠正项目路径为当前选择的文件，避免保存到目录或旧路径
        self.project.project_path = project_file
        self.project_data = self.project.to_dict()
        
        # 初始化图片索引
        image_annotations = self.project_data.get('image_annotations', {})
        if image_annotations:
            self.current_image_index = 0
        else:
            self.current_image_index = -1
            
        self.is_modified = False
        
        # 初始化模型管理
        project_dir = os.path.dirname(project_file)
        self._init_model_management(project_dir)
        
    def save_project(self) -> bool:
        """保存项目"""
        if self.project:
            try:
                # 合并并保留模型配置
                project_path = Path(self.project.project_path)
                project_data = self.project.to_dict()
                
                full_config = {}
                if project_path.exists():
                    try:
                        with open(project_path, 'r', encoding='utf-8') as f:
                            existing = json.load(f)
                            full_config = existing if isinstance(existing, dict) else {}
                    except Exception:
                        full_config = {}
                
                # 更新项目数据（顶层字段），保留其他键，如 model_config
                full_config.update(project_data)
                
                with open(project_path, 'w', encoding='utf-8') as f:
                    json.dump(full_config, f, ensure_ascii=False, indent=2)
                    
                self.is_modified = False
                return True
            except Exception as e:
                logger.error(f"保存项目失败: {e}")
                return False
        return False
        
    def close_project(self):
        """关闭项目"""
        self.project = None
        self.project_data = {}
        self.current_image_index = -1
        self.is_modified = False
        
        # 清理模型管理状态
        self.project_path = None
        self.models_dir = None
        self.config_file = None
        self.config_data = {}
        self.available_models = {}
        self.selected_model = None
        
    def is_project_open(self) -> bool:
        """检查项目是否已打开"""
        return self.project is not None
        
    def get_classes(self) -> List[Dict]:
        """获取类别列表"""
        if self.project:
            classes = []
            # 根据 class_id 排序，确保 UI 索引与ID一致
            for class_id, class_info in sorted(self.project.project_classes.items(), key=lambda kv: int(kv[0])):
                classes.append({
                    'id': int(class_id),
                    'name': class_info['name'],
                    'color': class_info['color']
                })
            return classes
        return []
        
    def add_class(self, name: str, color: str) -> bool:
        """添加类别"""
        if self.project:
            try:
                class_id = self.project.add_class(name, color)
                self.project_data = self.project.to_dict()
                self.is_modified = True
                # 立即保存修改，避免丢失
                self.save_project()
                return True
            except Exception as e:
                logger.error(f"添加类别失败: {e}")
                return False
        return False
    
    # 新增：根据新顺序重排项目类别
    def reorder_classes(self, new_order: List[int]) -> bool:
        if not self.project:
            return False
        result = self.project.reorder_project_classes(new_order)
        if result:
            self.project_data = self.project.to_dict()
            self.is_modified = True
            # 立即保存
            self.save_project()
        return result
    
    # 新增：更新某个类别的颜色
    def update_class_color(self, class_id: int, color: str) -> bool:
        if not self.project:
            return False
        result = self.project.update_project_class_color(class_id, color)
        if result:
            self.project_data = self.project.to_dict()
            self.is_modified = True
            # 立即保存
            self.save_project()
        return result
    
    # 模型管理方法
    def _init_model_management_simple(self, project_dir: str):
        """简化的模型管理初始化（不创建额外配置文件）"""
        self.project_path = Path(project_dir)
        self.models_dir = self.project_path / "models"
        # 使用统一的项目配置文件
        project_name = os.path.basename(project_dir)
        self.config_file = self.project_path / f"{project_name}.json"
        
        # 初始化默认模型配置数据（不保存到文件）
        self.config_data = {
            "models": {
                "default_model": None,
                "available_models": {}
            },
            "project_settings": {
                "selected_model": None,
                "auto_copy_model": True,
                "model_storage_path": "models",
                "class_filter_enabled": True,
                "only_project_classes": True,
                "project_classes": []
            }
        }
        
        # 解析模型配置数据
        models_config = self.config_data.get("models", {})
        self.available_models = models_config.get("available_models", {})
        
        project_settings = self.config_data.get("project_settings", {})
        self.selected_model = project_settings.get("selected_model")
    
    def _init_model_management(self, project_dir: str):
        """初始化模型管理"""
        self.project_path = Path(project_dir)
        self.models_dir = self.project_path / "models"
        # 使用统一的项目配置文件
        project_name = os.path.basename(project_dir)
        self.config_file = self.project_path / f"{project_name}.json"
        
        self._ensure_model_directories()
        self._load_model_config()
    
    def _ensure_model_directories(self):
        """确保必要的目录存在"""
        # 只在需要时创建models目录，不预先创建
        pass
    
    def _ensure_images_dir(self) -> Path:
        """确保项目 images 目录存在并返回路径"""
        images_dir = self.project_path / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        return images_dir
    
    def _load_model_config(self):
        """加载模型配置文件"""
        try:
            if self.config_file and self.config_file.exists():
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    full_config = json.load(f)
                    # 从项目配置文件中提取模型配置部分
                    self.config_data = full_config.get('model_config', {})
            else:
                self._create_default_model_config()
            
            self._parse_model_config()
            
        except Exception as e:
            self._create_default_model_config()
    
    def _create_default_model_config(self):
        """创建默认模型配置"""
        self.config_data = {
            "models": {
                "default_model": None,
                "available_models": {}
            },
            "project_settings": {
                "selected_model": None,
                "auto_copy_model": True,
                "model_storage_path": "models",
                "class_filter_enabled": True,
                "only_project_classes": True,
                "project_classes": []
            }
        }
        self._save_model_config()
    
    def _parse_model_config(self):
        """解析模型配置数据"""
        models_config = self.config_data.get("models", {})
        self.available_models = models_config.get("available_models", {})
        
        project_settings = self.config_data.get("project_settings", {})
        self.selected_model = project_settings.get("selected_model")
    
    def _save_model_config(self) -> bool:
        """保存模型配置到文件"""
        try:
            # 更新配置数据
            if "models" not in self.config_data:
                self.config_data["models"] = {}
            self.config_data["models"]["available_models"] = self.available_models
            
            if "project_settings" not in self.config_data:
                self.config_data["project_settings"] = {}
            self.config_data["project_settings"]["selected_model"] = self.selected_model
            
            # 保存到统一的项目配置文件
            if self.config_file:
                # 读取现有的项目配置
                full_config = {}
                if self.config_file.exists():
                    with open(self.config_file, 'r', encoding='utf-8') as f:
                        full_config = json.load(f)
                
                # 更新模型配置部分
                full_config['model_config'] = self.config_data
                
                # 保存完整配置
                with open(self.config_file, 'w', encoding='utf-8') as f:
                    json.dump(full_config, f, indent=2, ensure_ascii=False)
            
            return True
            
        except Exception as e:
            return False
    
    def add_model(self, model_name: str, model_config: Dict[str, Any]) -> bool:
        """添加模型到项目"""
        try:
            model_id = model_name.lower().replace(' ', '_')
            
            # 确保配置包含必要字段
            required_fields = ['name', 'path', 'model_classes']
            for field in required_fields:
                if field not in model_config:
                    return False
            
            self.available_models[model_id] = model_config
            
            # 如果这是第一个模型，自动设为选中
            if len(self.available_models) == 1:
                self.selected_model = model_id
            
            return self._save_model_config()
            
        except Exception as e:
            return False
    
    def remove_model(self, model_id: str) -> bool:
        """从项目中移除模型"""
        try:
            if model_id not in self.available_models:
                return False
            
            # 移除模型
            del self.available_models[model_id]
            
            # 如果移除的是当前选中的模型，需要重新选择
            if self.selected_model == model_id:
                remaining_models = list(self.available_models.keys())
                if remaining_models:
                    self.set_selected_model(remaining_models[0])
                else:
                    self.selected_model = None
            
            return self._save_model_config()
            
        except Exception as e:
            return False
    
    def get_available_models(self) -> Dict[str, Dict[str, Any]]:
        """获取可用模型列表"""
        return self.available_models.copy()
    
    def get_selected_model(self) -> Optional[str]:
        """获取当前选择的模型"""
        return self.selected_model
    
    def get_model_config(self, model_id: str) -> Optional[Dict[str, Any]]:
        """获取指定模型的配置"""
        return self.available_models.get(model_id)
    
    def set_selected_model(self, model_id: str) -> bool:
        """设置选择的模型"""    
        if model_id in self.available_models:
            self.selected_model = model_id
            
            # 确保配置数据结构完整
            if "project_settings" not in self.config_data:
                self.config_data["project_settings"] = {
                    "selected_model": None,
                    "auto_copy_model": True,
                    "model_storage_path": "models",
                    "class_filter_enabled": True,
                    "only_project_classes": True,
                    "project_classes": []
                }
            
            self.config_data["project_settings"]["selected_model"] = model_id
            
            return self._save_model_config()
        else:
            return False
    
    def get_model_file_path(self, model_id: str) -> Optional[str]:
        """获取模型文件路径"""
        model_config = self.get_model_config(model_id)
        if model_config:
            return model_config.get("path")
        return None
        
    def delete_class(self, class_id: int) -> bool:
        """删除类别"""
        if self.project:
            try:
                result = self.project.remove_class(class_id)
                if result:
                    self.project_data = self.project.to_dict()
                    self.is_modified = True
                    # 立即保存
                    self.save_project()
                return result
            except Exception as e:
                logger.error(f"删除类别失败: {e}")
                return False
        return False
        
    def import_images(self, file_paths: List[str]):
        """导入图片（拷贝到项目images目录）"""
        if not self.project:
            raise Exception("没有打开的项目")
            
        images_dir = self._ensure_images_dir()
        
        for file_path in file_paths:
            try:
                src_path = Path(file_path)
                if not src_path.exists():
                    logger.warning(f"源图片不存在: {file_path}")
                    continue
                
                dest_name = src_path.name
                dest_path = images_dir / dest_name
                if dest_path.exists():
                    stem = src_path.stem
                    suffix = src_path.suffix
                    idx = 1
                    while True:
                        candidate = images_dir / f"{stem}_{idx}{suffix}"
                        if not candidate.exists():
                            dest_path = candidate
                            break
                        idx += 1
                
                shutil.copy2(src_path, dest_path)
                
                # 获取拷贝后图片尺寸
                with Image.open(dest_path) as img:
                    width, height = img.size
                
                # 添加到项目，使用项目内图片路径
                self.project.add_image(str(dest_path), width, height)
                
            except Exception as e:
                logger.error(f"导入图片失败 {file_path}: {e}")
                
        self.project_data = self.project.to_dict()
        self.is_modified = True
        # 立即保存导入结果
        self.save_project()
        
        # 如果是第一次添加图片，设置当前索引并加载第一张图片
        if self.current_image_index == -1 and self.project.image_annotations:
            self.current_image_index = 0
            
    def import_image_folder(self, folder_path: str) -> int:
        """导入图片文件夹（拷贝到项目images目录）"""
        if not self.project:
            raise Exception("没有打开的项目")
            
        images_dir = self._ensure_images_dir()
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
        count = 0
        
        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if Path(file).suffix.lower() in image_extensions:
                    src_path = Path(root) / file
                    try:
                        dest_name = Path(file).name
                        dest_path = images_dir / dest_name
                        if dest_path.exists():
                            stem = Path(file).stem
                            suffix = Path(file).suffix
                            idx = 1
                            while True:
                                candidate = images_dir / f"{stem}_{idx}{suffix}"
                                if not candidate.exists():
                                    dest_path = candidate
                                    break
                                idx += 1
                        shutil.copy2(src_path, dest_path)
                        with Image.open(dest_path) as img:
                            width, height = img.size
                        self.project.add_image(str(dest_path), width, height)
                        count += 1
                    except Exception as e:
                        logger.error(f"导入图片失败 {src_path}: {e}")
        
        self.project_data = self.project.to_dict()
        self.is_modified = True
        # 立即保存导入结果
        self.save_project()
        
        if self.current_image_index == -1 and self.project.image_annotations:
            self.current_image_index = 0
        
        return count
        
    def import_classes_from_file(self, file_path: str) -> int:
        """从文件导入类别"""
        if not self.project:
            raise Exception("没有打开的项目")
            
        count = 0
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    class_name = line.strip()
                    if class_name:
                        # 使用随机颜色
                        import random
                        color = f"#{random.randint(0, 255):02x}{random.randint(0, 255):02x}{random.randint(0, 255):02x}"
                        if self.add_class(class_name, color):
                            count += 1
        except Exception as e:
            logger.error(f"导入类别文件失败: {e}")
            raise
            
        # 批量导入后统一保存一次，确保落盘
        self.project_data = self.project.to_dict()
        self.is_modified = True
        self.save_project()
        
        return count
        
    def import_yolo_annotations(self, folder_path: str) -> int:
        """导入YOLO标注"""
        if not self.project:
            raise Exception("没有打开的项目")
            
        count = 0
        labels_dir = Path(folder_path)
        
        for label_file in labels_dir.glob("*.txt"):
            try:
                # 查找对应的图片文件
                image_name = label_file.stem
                image_path = None
                
                # 在项目中查找匹配的图片
                for img_path in self.project.image_annotations.keys():
                    if Path(img_path).stem == image_name:
                        image_path = img_path
                        break
                        
                if not image_path:
                    logger.warning(f"未找到对应图片: {image_name}")
                    continue
                    
                # 读取标注文件
                img_annotation = self.project.get_image_annotation(image_path)
                if not img_annotation:
                    continue
                    
                # 清空现有标注
                img_annotation.clear_annotations()
                
                # 解析YOLO格式标注
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            center_x = float(parts[1])
                            center_y = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            
                            # 转换为像素坐标
                            bbox = BoundingBox.from_yolo_format(
                                center_x, center_y, width, height,
                                img_annotation.image_width, img_annotation.image_height
                            )
                            
                            # 添加标注
                            img_annotation.add_annotation(bbox, class_id)
                            
                count += 1
                
            except Exception as e:
                logger.error(f"导入标注文件失败 {label_file}: {e}")
                
        self.project_data = self.project.to_dict()
        self.is_modified = True
        # 立即保存导入的标注
        self.save_project()
        return count
        
    def export_annotations(self, output_dir: str) -> int:
        """导出标注"""
        if not self.project:
            raise Exception("没有打开的项目")
            
        try:
            self.project.export_yolo_format(output_dir)
            return len(self.project.image_annotations)
        except Exception as e:
            logger.error(f"导出标注失败: {e}")
            raise
            
    def get_current_image(self) -> Optional[str]:
        """获取当前图片路径"""
        if self.project and self.project.image_annotations:
            image_paths = list(self.project.image_annotations.keys())
            if 0 <= self.current_image_index < len(image_paths):
                return image_paths[self.current_image_index]
        return None
        
    def get_current_image_index(self) -> int:
        """获取当前图片索引"""
        return self.current_image_index
        
    def get_total_images(self) -> int:
        """获取图片总数"""
        if self.project:
            return len(self.project.image_annotations)
        return 0
        
    def next_image(self) -> bool:
        """切换到下一张图片"""
        if self.project and self.project.image_annotations:
            image_count = len(self.project.image_annotations)
            if self.current_image_index < image_count - 1:
                self.current_image_index += 1
                return True
        return False
        
    def prev_image(self) -> bool:
        """切换到上一张图片"""      
        if self.project and self.current_image_index > 0:
            self.current_image_index -= 1
            return True
        return False
        
    def switch_to_image(self, index: int) -> bool:
        """切换到指定索引的图片"""
        if self.project and self.project.image_annotations:
            image_count = len(self.project.image_annotations)
            if 0 <= index < image_count:
                self.current_image_index = index
                return True
        return False
        
    def delete_current_image(self) -> bool:
        """删除当前图片"""
        current_image = self.get_current_image()
        if current_image and self.project:
            try:
                # 从项目中删除图片
                self.project.remove_image(current_image)
                self.project_data = self.project.to_dict()
                self.is_modified = True
                # 立即保存删除结果
                self.save_project()
                
                # 调整当前索引
                image_count = len(self.project.image_annotations)
                if image_count == 0:
                    self.current_image_index = -1
                elif self.current_image_index >= image_count:
                    self.current_image_index = image_count - 1
                    
                return True
            except Exception as e:
                logger.error(f"删除图片失败: {e}")
                return False
        return False
        
    def get_image_annotations(self, image_path: str) -> List[Dict]:
        """获取图片的标注列表"""
        if self.project:
            img_annotation = self.project.get_image_annotation(image_path)
            if img_annotation:
                annotations = []
                for ann in img_annotation.annotations:
                    annotations.append({
                        'bbox': ann.bbox.to_dict(),
                        'class_id': ann.class_id,
                        'confidence': ann.confidence,
                        'annotation_id': ann.annotation_id
                    })
                return annotations
        return []
        
    def save_image_annotations(self, image_path: str, annotations: List[Dict]):
        """保存图片的标注"""
        if self.project:
            img_annotation = self.project.get_image_annotation(image_path)
            if img_annotation:
                # 清空现有标注
                img_annotation.clear_annotations()
                
                # 添加新标注
                for ann_data in annotations:
                    bbox_data = ann_data['bbox']
                    bbox = BoundingBox(
                        bbox_data['x'], bbox_data['y'],
                        bbox_data['width'], bbox_data['height']
                    )
                    img_annotation.add_annotation(
                        bbox, ann_data['class_id'], ann_data.get('confidence', 1.0)
                    )
                    
                self.project_data = self.project.to_dict()
                self.is_modified = True
                # 立即保存标注
                self.save_project()

class ImageFallbackHandler:
    """图片加载失败处理类"""
    
    def __init__(self):
        self._error_icon_cache = {}
        self._error_photo_cache = {}
    
    def create_error_icon(self, size=(60, 60), bg_color='#f0f0f0', text_color='#666666'):
        """创建错误图标
        
        Args:
            size: 图标尺寸 (width, height)
            bg_color: 背景颜色
            text_color: 文字颜色
            
        Returns:
            PIL.Image: 错误图标图像
        """
        cache_key = f"{size}_{bg_color}_{text_color}"
        if cache_key in self._error_icon_cache:
            return self._error_icon_cache[cache_key]
        
        # 创建图像
        img = Image.new('RGB', size, bg_color)
        draw = ImageDraw.Draw(img)
        
        # 绘制边框
        border_color = '#cccccc'
        draw.rectangle([0, 0, size[0]-1, size[1]-1], outline=border_color, width=1)
        
        # 绘制X符号表示错误
        margin = size[0] // 6
        x1, y1 = margin, margin
        x2, y2 = size[0] - margin, size[1] - margin
        
        # 绘制X的两条线
        draw.line([x1, y1, x2, y2], fill=text_color, width=2)
        draw.line([x1, y2, x2, y1], fill=text_color, width=2)
        
        # 添加"ERROR"文字（如果尺寸足够大�?
        if size[0] >= 60 and size[1] >= 60:
            try:
                # 尝试使用默认字体
                font_size = max(8, min(12, size[0] // 8))
                try:
                    font = ImageFont.truetype("arial.ttf", font_size)
                except:
                    font = ImageFont.load_default()
                
                text = "ERROR"
                # 获取文字尺寸
                bbox = draw.textbbox((0, 0), text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
                
                # 计算文字位置（底部居中）
                text_x = (size[0] - text_width) // 2
                text_y = size[1] - text_height - 5
                
                draw.text((text_x, text_y), text, fill=text_color, font=font)
            except Exception as e:
                pass
        
        # 缓存图标
        self._error_icon_cache[cache_key] = img
        return img
    
    def create_error_photo(self, size=(60, 60), bg_color='#f0f0f0', text_color='#666666'):
        """创建错误图标的PhotoImage对象
        
        Args:
            size: 图标尺寸
            bg_color: 背景颜色
            text_color: 文字颜色
            
        Returns:
            ImageTk.PhotoImage: 可用于Tkinter的图像对象
        """
        cache_key = f"{size}_{bg_color}_{text_color}"
        if cache_key in self._error_photo_cache:
            return self._error_photo_cache[cache_key]
        
        # 创建错误图标
        error_img = self.create_error_icon(size, bg_color, text_color)
        
        # 转换为PhotoImage
        photo = ImageTk.PhotoImage(error_img)
        
        # 缓存PhotoImage
        self._error_photo_cache[cache_key] = photo
        return photo
    
    def clear_cache(self):
        """清空缓存"""
        self._error_icon_cache.clear()
        self._error_photo_cache.clear()

if __name__ == "__main__":
    try:
        logger.info("启动YOLO图像标注工具")
        logger.info(f"当前工作目录: {Path.cwd()}")
        # 创建应用程序
        root = tk.Tk()        
        app = MainWindow(root)
        logger.info("应用程序启动成功")
        root.mainloop()
    except Exception as e:
        logger.error(f"应用程序启动失败: {e}")
        sys.exit(1)