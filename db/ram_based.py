from enum import Enum
from dataclasses import dataclass
from typing import Optional
 
class SearchMode(Enum):
    DISCOVERY = "discovery"   # Tìm kiếm rộng trên toàn bộ index
    CONFIRMING = "confirming" # Chờ xác nhận tài liệu cụ thể
    FOCUSED = "focused"       # Truy vấn tập trung vào 1 media_file_id
 
@dataclass
class UserSession:
    mode: SearchMode = SearchMode.DISCOVERY
    pending_file_id: Optional[int] = None
    pending_file_name: Optional[str] = None
    locked_file_id: Optional[int] = None
    pending_question: Optional[str] = None
    top_k_file_ids: Optional[list[int]] = None  # Store top-K document IDs from discovery (grows as BFS expands)
    current_level: int = 0                      # Highest BFS level reached — used as floor for next query's loop
 
# Giả lập store trong RAM
SESSION_STORE: dict[str, UserSession] = {}
 
def get_user_session(user_id: str = "default") -> UserSession:
    if user_id not in SESSION_STORE:
        SESSION_STORE[user_id] = UserSession()
    return SESSION_STORE[user_id]
 
def set_user_session(user_id: str, session: UserSession):
    SESSION_STORE[user_id] = session