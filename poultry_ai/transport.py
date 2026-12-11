"""Lapisan komunikasi IoT (HTTP, USB Serial, dan MQTT opsional) untuk POULTRY SMARTBOX."""

from __future__ import annotations

import json
import queue
from datetime import datetime
from typing import Any

import requests


def _clean_base_url(url: str) -> str:
    return url.strip().rstrip("/")


def fetch_telemetry_http(base_url: str, timeout: float = 3.0) -> dict[str, Any]:
    url = f"{_clean_base_url(base_url)}/telemetry"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if "error" in data and "temp_c" not in data:
        raise RuntimeError(f"ESP32 belum punya sampel: {data['error']}")
    return data


def push_prediction_http(
    base_url: str,
    label: str,
    confidence: float | None = None,
    source: str = "python_http",
    timeout: float = 3.0,
) -> dict[str, Any]:
    url = f"{_clean_base_url(base_url)}/prediction"
    payload: dict[str, Any] = {"prediction": label, "source": source}
    if confidence is not None:
        payload["confidence"] = round(float(confidence), 4)
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_camera_status(cam_base_url: str, timeout: float = 2.5) -> dict[str, Any]:
    url = f"{_clean_base_url(cam_base_url)}/status"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_camera_snapshot(cam_base_url: str, timeout: float = 4.0) -> bytes:
    url = f"{_clean_base_url(cam_base_url)}/foto"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    content_type = resp.headers.get("Content-Type", "")
    if "image/jpeg" not in content_type and not resp.content.startswith(b"\xff\xd8"):
        raise RuntimeError("Respons /foto bukan JPEG valid.")
    return resp.content


def trigger_camera_flash(cam_base_url: str, on: bool = True, timeout: float = 2.5) -> bool:
    """Menyalakan (3 detik) atau mematikan lampu flash GPIO4 pada ESP32-CAM jika endpoint tersedia."""
    path = "/lampu/nyala" if on else "/lampu/mati"
    url = f"{_clean_base_url(cam_base_url)}{path}"
    resp = requests.post(url, timeout=timeout, allow_redirects=False)
    return resp.status_code in (200, 302, 303)


class SerialTransport:
    """Komunikasi dua arah dengan ESP32 via USB Serial (115200 baud)."""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 1.0) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Package 'pyserial' belum terpasang. Jalankan: pip install pyserial") from exc

        self._ser = serial.Serial(port, baudrate=baudrate, timeout=timeout)

    def close(self) -> None:
        if getattr(self, "_ser", None) and self._ser.is_open:
            self._ser.close()

    def read_telemetry(self, max_lines: int = 10) -> dict[str, Any] | None:
        for _ in range(max_lines):
            raw = self._ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("{"):
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "dht_valid" in data or "uptime_ms" in data:
                return data
        return None

    def send_prediction(self, label: str, confidence: float | None = None) -> None:
        if confidence is not None:
            cmd = f"PRED:{label},{confidence:.2f}\n"
        else:
            cmd = f"PRED:{label}\n"
        self._ser.write(cmd.encode("utf-8"))
        self._ser.flush()

    def sync_rtc(self, dt: datetime | None = None) -> None:
        now = dt or datetime.now()
        cmd = f"SET_TIME:{now.strftime('%Y-%m-%dT%H:%M:%S')}\n"
        self._ser.write(cmd.encode("utf-8"))
        self._ser.flush()


class MqttTransport:
    """Subscriber & Publisher MQTT opsional (kompatibel dengan arsitektur HiveMQ)."""

    def __init__(self, broker: str, port: int, topic_telemetry: str, topic_prediction: str) -> None:
        try:
            import paho.mqtt.client as mqtt  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Package 'paho-mqtt' belum terpasang. Jalankan: pip install paho-mqtt") from exc

        self.topic_telemetry = topic_telemetry
        self.topic_prediction = topic_prediction
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=50)
        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        def on_connect(client, userdata, flags, reason_code, properties=None):
            del userdata, flags, reason_code, properties
            client.subscribe(self.topic_telemetry)

        def on_message(client, userdata, msg):
            del client, userdata
            try:
                payload = json.loads(msg.payload.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
            self._queue.put(payload)

        self._client.on_connect = on_connect
        self._client.on_message = on_message
        self._client.connect(broker, port, keepalive=60)
        self._client.loop_start()

    def read_telemetry(self, timeout: float = 3.0) -> dict[str, Any] | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def send_prediction(self, label: str, confidence: float | None = None) -> None:
        payload: dict[str, Any] = {"prediction": label, "source": "python_mqtt"}
        if confidence is not None:
            payload["confidence"] = round(float(confidence), 4)
        self._client.publish(self.topic_prediction, json.dumps(payload))

    def close(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()


def list_serial_ports() -> list[str]:
    try:
        from serial.tools import list_ports  # type: ignore
    except ImportError:
        return []
    return [p.device for p in list_ports.comports()]
