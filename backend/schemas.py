"""Pydantic v2 request/response schemas."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.telemetry_time import valid_capture_time

_orm = ConfigDict(from_attributes=True)


# --- auth ---
class RegisterRequest(BaseModel):
    phone: str = Field(min_length=4, max_length=20)
    password: str = Field(min_length=4)
    name: str | None = None
    language: str | None = None  # "kn" | "en"


class LoginRequest(BaseModel):
    phone: str
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class FarmerOut(BaseModel):
    model_config = _orm
    id: int
    phone: str
    name: str | None
    language: str


# --- farm / node ---
class FarmCreate(BaseModel):
    name: str
    crop_type: str = "sugarcane"
    village: str | None = None
    area_acres: float | None = None


class FarmOut(BaseModel):
    model_config = _orm
    id: int
    name: str
    crop_type: str
    village: str | None
    area_acres: float | None
    created_at: datetime


class NodeCreate(BaseModel):
    id: str  # hardware/device id, chosen by the deployer
    name: str | None = None
    location: str | None = None


class NodeHealthOut(BaseModel):
    model_config = _orm
    status: str
    last_seen: datetime | None
    battery: float | None
    wifi_strength: int | None
    firmware_version: str | None
    gps_available: bool | None
    camera_available: bool | None
    storage_available: bool | None


class NodeOut(BaseModel):
    model_config = _orm
    id: str
    farm_id: int
    name: str | None
    location: str | None
    # The device key, returned only when it is created or rotated (it is stored
    # hashed and cannot be shown again). None in listings.
    api_key: str | None = None
    created_at: datetime
    health: NodeHealthOut | None = None


# --- node telemetry inputs (device -> backend) ---
class SensorIn(BaseModel):
    temperature: float | None = Field(default=None, ge=-40, le=80, allow_inf_nan=False)
    humidity: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    soil_moisture: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    battery: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    timestamp: datetime | None = None
    reading_id: str | None = Field(default=None, min_length=1, max_length=64,
                                  pattern=r"^[A-Za-z0-9._-]+$")
    timestamp_quality: Literal["device", "received", "unknown"] | None = None

    @field_validator("temperature", "humidity", "soil_moisture", "battery", mode="before")
    @classmethod
    def reject_boolean_measurements(cls, value):
        if isinstance(value, bool):
            raise ValueError("sensor measurements must be numeric or null, not boolean")
        return value

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime | None) -> datetime | None:
        return valid_capture_time(value) if value is not None else None

    @model_validator(mode="after")
    def validate_capture(self) -> "SensorIn":
        if self.timestamp_quality is None:
            self.timestamp_quality = ("device" if self.timestamp is not None else
                                      "unknown" if self.reading_id else "received")
        if self.timestamp_quality == "device" and self.timestamp is None:
            raise ValueError("device timestamp quality requires a timestamp")
        if self.timestamp_quality != "device" and self.timestamp is not None:
            raise ValueError("a capture timestamp requires device timestamp quality")
        if self.timestamp_quality == "received" and self.reading_id is not None:
            raise ValueError("identified samples need device or unknown timestamp quality")
        return self


class HeartbeatIn(BaseModel):
    source: str = "esp32"  # esp32 | phone
    battery: float | None = Field(default=None, ge=0, le=100, allow_inf_nan=False)
    wifi_strength: int | None = None
    firmware_version: str | None = None
    gps_available: bool | None = None
    camera_available: bool | None = None
    storage_available: bool | None = None


class SensorReadingOut(BaseModel):
    model_config = _orm
    id: int
    node_id: str
    farm_id: int
    temperature: float | None
    humidity: float | None
    soil_moisture: float | None
    battery: float | None
    timestamp: datetime
    observation_id: str | None
    reading_id: str | None = None
    received_at: datetime | None = None
    timestamp_quality: str | None = None


class AlertOut(BaseModel):
    model_config = _orm
    id: int
    farm_id: int
    node_id: str | None
    type: str
    severity: str
    message: str
    value: float | None
    resolved: bool
    created_at: datetime
    resolved_at: datetime | None = None
    resolution: str | None = None


# --- observation ---
class ObservationOut(BaseModel):
    model_config = _orm
    id: str
    farm_id: int
    node_id: str
    timestamp: datetime
    gps_lat: float | None
    gps_long: float | None
    image_path: str | None
    temperature: float | None
    humidity: float | None
    soil_moisture: float | None
    ai_summary: str | None
    sensor_timestamp: datetime | None = None
    sensor_timestamp_quality: str | None = None


# --- chat ---
class ChatRequest(BaseModel):
    farm_id: int
    question: str
    # Answer engine for this question; missing -> LLM_PROVIDER from .env.
    provider: Literal["groq", "sarvam_finetuned"] | None = None


class ChatResponse(BaseModel):
    question: str
    answer: str          # the model's answer only: never any fact-check (QA) text
    language: str
    # One soft line for the farmer when the fact check flagged something; the UI
    # shows it under the answer with a small warning icon. None: nothing flagged.
    fact_check_note: str | None = None
    # Audit data, not for display: the claims the grounding check could not find
    # in the model's context (the full QA caveat goes to the server log only).
    unsupported_claims: list[str] = []
    # Groq grounding check: checked | unavailable | skipped (token budget).
    fact_check: str | None = None
    provider: str | None = None          # the engine that wrote this answer
    answer_seconds: float | None = None  # time in that engine
    fact_check_seconds: float | None = None
    # The model's own text (the same as `answer` since QA text left the answer).
    raw_answer: str | None = None
    # Retrieved knowledge chunks: source document, section and score.
    sources: list[dict] = []
    # v10 only: it refused and was asked once more with the other query rewrite's chunks.
    retry: dict | None = None


# --- voice ---
class VoiceAnswer(BaseModel):
    transcript: str
    answer: str
    language: str
    audio_base64: str  # spoken answer (WAV); empty if TTS unavailable
    fact_check_note: str | None = None  # as ChatResponse: soft line, shown with a warning icon


class SpeakRequest(BaseModel):
    text: str
    language: str | None = None


class SpeakResponse(BaseModel):
    language: str
    audio_base64: str


# --- farm intelligence ---
class HealthOut(BaseModel):
    score: int
    status: str
    reasons: list[str]


class TrendOut(BaseModel):
    metric: str
    current: float
    previous: float
    delta: float
    direction: str
    unit: str
    days_ago: int


class SensorSnapshot(BaseModel):
    temperature: float | None
    humidity: float | None
    soil_moisture: float | None
    timestamp: datetime | None = None
    timestamp_quality: str | None = None
    status: Literal["fresh", "partial", "stale", "unavailable"] = "unavailable"
    node_id: str | None = None
    fresh_seconds: int = 180


class FarmSummaryOut(BaseModel):
    farm_id: int
    name: str
    crop_type: str
    location: str
    health: HealthOut
    last_observation_time: datetime | None
    sensor_snapshot: SensorSnapshot
    trends: list[TrendOut]
    active_alerts: list[AlertOut]
    ai_summary: str | None
    latest_observation: ObservationOut | None
