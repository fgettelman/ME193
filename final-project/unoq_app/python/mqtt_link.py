"""MQTT over WebSockets (ws://test.mosquitto.org:8080). paho runs its own network thread."""

from __future__ import annotations

import time

import paho.mqtt.client as mqtt

import settings as S


class Link:
    def __init__(self, on_text, client_id=None):
        self.on_text = on_text
        self.connected = False
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="websockets",
                             client_id=client_id or f"snowq-{S.NAME}-{int(time.time()) % 100000}")
        self.c.ws_set_options(path=S.WS_PATH)
        self.c.reconnect_delay_set(min_delay=1, max_delay=30)   # auto-reconnect with backoff
        self.c.on_connect = self._on_connect
        self.c.on_disconnect = self._on_disconnect
        self.c.on_message = self._on_message

    def start(self):
        self.c.connect_async(S.BROKER, S.PORT, keepalive=30)
        self.c.loop_start()

    def _on_connect(self, c, userdata, flags, rc, props=None):
        self.connected = not rc.is_failure
        print(f"MQTT connected ({rc}); subscribing {S.CMD_TOPIC}")
        if self.connected:
            c.subscribe(S.CMD_TOPIC, qos=0)       # never the status topic: no loops

    def _on_disconnect(self, c, userdata, flags, rc, props=None):
        self.connected = False
        print(f"MQTT disconnected ({rc}); paho will reconnect")

    def _on_message(self, c, userdata, msg):
        t = time.monotonic()
        try:
            text = msg.payload.decode("utf-8", errors="replace")
        except Exception:
            return
        try:
            self.on_text(text, t)
        except Exception as e:                     # never let one bad message kill the thread
            print(f"message handler error: {e}")

    def publish(self, topic, msg):
        self.c.publish(topic, str(msg)[:1000], qos=0)
