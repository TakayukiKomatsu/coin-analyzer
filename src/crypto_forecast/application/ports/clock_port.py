"""Port for time operations - enables testing with controlled time."""

from abc import ABC, abstractmethod
from datetime import datetime


class ClockPort(ABC):
    """Interface for time operations."""

    @abstractmethod
    def now(self) -> datetime:
        """Get current UTC datetime."""
        pass

    @abstractmethod
    def now_iso(self) -> str:
        """Get current UTC datetime as ISO string."""
        pass
