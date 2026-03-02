"""AI Agent 基类"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Agent 基类"""
    
    def __init__(self, tools: 'AgentTools', memory: 'AgentMemory'):
        self.tools = tools
        self.memory = memory
        self.max_retries = 3
        self.current_retry = 0
        self.name = self.__class__.__name__
    
    @abstractmethod
    def execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行任务
        
        Args:
            task: 任务描述字典
        
        Returns:
            执行结果字典
        """
        pass
    
    def log(self, message: str, level: str = "info"):
        """记录日志"""
        log_func = getattr(logger, level)
        log_func(f"[{self.name}] {message}")
    
    def retry_on_failure(self, func, *args, **kwargs):
        """失败时重试"""
        while self.current_retry < self.max_retries:
            try:
                result = func(*args, **kwargs)
                if result.get("success", False):
                    return result
                else:
                    self.log(f"Attempt {self.current_retry + 1} failed, retrying...", "warning")
                    self.current_retry += 1
            except Exception as e:
                self.log(f"Error: {e}, retrying...", "error")
                self.current_retry += 1
        
        self.log(f"Failed after {self.max_retries} retries", "error")
        return {"success": False, "error": "Max retries exceeded"}
