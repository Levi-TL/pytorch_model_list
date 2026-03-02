"""Agent 记忆系统"""

import time
from typing import Any, Dict, List, Optional
import json


class AgentMemory:
    """Agent 的记忆系统，用于跨步骤共享信息"""
    
    def __init__(self):
        self.short_term: Dict[str, Any] = {}  # 当前任务的临时信息
        self.long_term: Dict[str, Any] = {}   # 跨任务的持久信息
        self.history: List[Dict] = []         # 操作历史
    
    def store(self, key: str, value: Any, persistent: bool = False):
        """
        存储信息
        
        Args:
            key: 键
            value: 值
            persistent: 是否持久化（存入 long_term）
        """
        if persistent:
            self.long_term[key] = value
        else:
            self.short_term[key] = value
        
        self.history.append({
            "action": "store",
            "key": key,
            "persistent": persistent,
            "timestamp": time.time()
        })
    
    def retrieve(self, key: str) -> Optional[Any]:
        """
        检索信息
        
        Args:
            key: 键
        
        Returns:
            值（优先从 short_term 查找，然后 long_term）
        """
        return self.short_term.get(key) or self.long_term.get(key)
    
    def clear_short_term(self):
        """清除短期记忆"""
        self.short_term = {}
        self.history.append({
            "action": "clear_short_term",
            "timestamp": time.time()
        })
    
    def get_history(self) -> List[Dict]:
        """获取操作历史"""
        return self.history
    
    def save_to_file(self, filepath: str):
        """保存记忆到文件"""
        data = {
            "short_term": self.short_term,
            "long_term": self.long_term,
            "history": self.history
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def load_from_file(self, filepath: str):
        """从文件加载记忆"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        self.short_term = data.get("short_term", {})
        self.long_term = data.get("long_term", {})
        self.history = data.get("history", [])
