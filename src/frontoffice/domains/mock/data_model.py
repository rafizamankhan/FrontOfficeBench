"""Mock domain: a generic business with customers, providers, services, open slots and appointments."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from frontoffice.environment.db import DB


class Clock(BaseModel):
    now: str  # YYYY-MM-DDTHH:MM, the simulated present; tools never read the real clock
    weekday: str


class Business(BaseModel):
    name: str
    cancel_reasons: list[str]


class Customer(BaseModel):
    customer_id: str
    name: str
    phone: str
    appointment_ids: list[str]


class Provider(BaseModel):
    provider_id: str
    name: str
    service_ids: list[str]
    open_slots: list[str]  # start times still free, kept sorted


class Service(BaseModel):
    service_id: str
    name: str
    duration_min: int


class Appointment(BaseModel):
    appointment_id: str
    customer_id: str
    service_id: str
    provider_id: str
    start: str
    status: Literal["scheduled", "cancelled"]
    cancel_reason: str | None = None


class MockDB(DB):
    clock: Clock
    business: Business
    customers: dict[str, Customer]
    providers: dict[str, Provider]
    services: dict[str, Service]
    appointments: dict[str, Appointment]
    next_appointment_number: int
