# websocket_manager.py - Real-time progress updates
"""
WebSocket manager for real-time progress updates
Similar to how Meshy.ai shows generation progress
"""

from typing import Dict, Set
from fastapi import WebSocket, WebSocketDisconnect
import json
import logging

logger = logging.getLogger(__name__)

class ConnectionManager:
    """Manage WebSocket connections for real-time updates"""

    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.job_subscribers: Dict[str, Set[str]] = {}

    async def connect(self, websocket: WebSocket, client_id: str):
        """Accept new WebSocket connection"""
        await websocket.accept()
        self.active_connections[client_id] = websocket
        logger.info(f"Client {client_id} connected")

    def disconnect(self, client_id: str):
        """Remove disconnected client"""
        if client_id in self.active_connections:
            del self.active_connections[client_id]

        # Remove from all subscriptions
        for job_id in self.job_subscribers:
            if client_id in self.job_subscribers[job_id]:
                self.job_subscribers[job_id].remove(client_id)

        logger.info(f"Client {client_id} disconnected")

    def subscribe_to_job(self, client_id: str, job_id: str):
        """Subscribe client to job updates"""
        if job_id not in self.job_subscribers:
            self.job_subscribers[job_id] = set()
        self.job_subscribers[job_id].add(client_id)

    async def send_job_update(self, job_id: str, data: dict):
        """Send update to all clients subscribed to a job"""
        if job_id in self.job_subscribers:
            message = json.dumps({
                "type": "job_update",
                "job_id": job_id,
                "data": data
            })

            # Send to all subscribers
            for client_id in self.job_subscribers[job_id]:
                if client_id in self.active_connections:
                    try:
                        await self.active_connections[client_id].send_text(message)
                    except Exception as e:
                        logger.error(f"Failed to send to {client_id}: {e}")

    async def send_personal_message(self, message: str, client_id: str):
        """Send message to specific client"""
        if client_id in self.active_connections:
            await self.active_connections[client_id].send_text(message)

    async def broadcast(self, message: str):
        """Broadcast message to all connected clients"""
        for connection in self.active_connections.values():
            try:
                await connection.send_text(message)
            except:
                pass

manager = ConnectionManager()