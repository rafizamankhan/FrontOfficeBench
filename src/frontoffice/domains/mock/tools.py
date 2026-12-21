"""Mock tools: 10 tools the agent can call, plus hidden assert_* checks for the grader.

Tools stay deliberately thin. They refuse impossible requests (a taken slot, a provider who can't do the service)
but never apply the policy for the agent: confirming with the caller, picking the earliest slot the caller can make
and deciding when to transfer are the agent's job.
"""

from __future__ import annotations

from typing import Any

from frontoffice.domains.mock.data_model import Appointment, MockDB
from frontoffice.environment.toolkit import ToolError, ToolKit, ToolType, is_tool


class MockTools(ToolKit):
    db: MockDB

    # ---- helpers -------------------------------------------------------------------------------------------------
    def _customer(self, customer_id: str):
        c = self.db.customers.get(customer_id)
        if c is None:
            raise ToolError("CUSTOMER_NOT_FOUND", f"No customer {customer_id}.")
        return c

    def _provider(self, provider_id: str):
        p = self.db.providers.get(provider_id)
        if p is None:
            raise ToolError("PROVIDER_NOT_FOUND", f"No provider {provider_id}.")
        return p

    def _service(self, service_id: str):
        s = self.db.services.get(service_id)
        if s is None:
            raise ToolError("SERVICE_NOT_FOUND", f"No service {service_id}.")
        return s

    def _appointment(self, appointment_id: str) -> Appointment:
        a = self.db.appointments.get(appointment_id)
        if a is None:
            raise ToolError("APPOINTMENT_NOT_FOUND", f"No appointment {appointment_id}.")
        return a

    def _take_slot(self, provider_id: str, service_id: str, start: str) -> None:
        p = self._provider(provider_id)
        self._service(service_id)
        if service_id not in p.service_ids:
            raise ToolError("PROVIDER_CANNOT_PERFORM", f"{p.name} does not offer {service_id}.")
        if start not in p.open_slots:
            raise ToolError("SLOT_UNAVAILABLE", f"{p.name} has no open slot at {start}.")
        p.open_slots.remove(start)

    def _free_slot(self, provider_id: str, start: str) -> None:
        p = self._provider(provider_id)
        if start not in p.open_slots:
            p.open_slots = sorted(p.open_slots + [start])

    # ---- read ----------------------------------------------------------------------------------------------------
    @is_tool(ToolType.READ)
    def find_customer_by_phone(self, phone: str) -> dict[str, Any]:
        """Find a customer by phone number (format 518-555-0100). Returns the customer_id."""
        for c in sorted(self.db.customers.values(), key=lambda c: c.customer_id):
            if c.phone == phone.strip():
                return {"customer_id": c.customer_id}
        raise ToolError("CUSTOMER_NOT_FOUND", f"No customer with phone {phone}.")

    @is_tool(ToolType.READ)
    def get_customer_details(self, customer_id: str) -> dict[str, Any]:
        """Get a customer's name, phone and appointment IDs."""
        return self._customer(customer_id).model_dump()

    @is_tool(ToolType.READ)
    def list_services(self) -> list[dict[str, Any]]:
        """List the services the business offers, with service_id, name and duration in minutes."""
        return [s.model_dump() for s in sorted(self.db.services.values(), key=lambda s: s.service_id)]

    @is_tool(ToolType.READ)
    def search_availability(self, service_id: str, date: str) -> list[dict[str, Any]]:
        """List open slots for a service on a date (YYYY-MM-DD), sorted by start time then provider.

        Each slot has provider_id, provider name and start (YYYY-MM-DDTHH:MM).
        """
        self._service(service_id)
        slots = [
            {"provider_id": p.provider_id, "provider_name": p.name, "start": s}
            for p in self.db.providers.values()
            if service_id in p.service_ids
            for s in p.open_slots
            if s.startswith(date)
        ]
        return sorted(slots, key=lambda x: (x["start"], x["provider_id"]))

    @is_tool(ToolType.READ)
    def get_appointment_details(self, appointment_id: str) -> dict[str, Any]:
        """Get an appointment's customer, service, provider, start time and status."""
        return self._appointment(appointment_id).model_dump()

    # ---- write ---------------------------------------------------------------------------------------------------
    @is_tool(ToolType.WRITE)
    def create_appointment(self, customer_id: str, service_id: str, provider_id: str, start: str) -> dict[str, Any]:
        """Book an appointment in an open slot. Only call after the caller has explicitly confirmed the details."""
        c = self._customer(customer_id)
        self._take_slot(provider_id, service_id, start)
        appt_id = f"A{self.db.next_appointment_number:03d}"
        self.db.next_appointment_number += 1
        appt = Appointment(appointment_id=appt_id, customer_id=customer_id, service_id=service_id,
                           provider_id=provider_id, start=start, status="scheduled")
        self.db.appointments[appt_id] = appt
        c.appointment_ids = sorted(c.appointment_ids + [appt_id])
        return appt.model_dump()

    @is_tool(ToolType.WRITE)
    def reschedule_appointment(self, appointment_id: str, provider_id: str, start: str) -> dict[str, Any]:
        """Move a scheduled appointment to another open slot (same service). Only call after explicit confirmation."""
        a = self._appointment(appointment_id)
        if a.status != "scheduled":
            raise ToolError("APPOINTMENT_NOT_ACTIVE", f"{appointment_id} is {a.status}.")
        self._take_slot(provider_id, a.service_id, start)
        self._free_slot(a.provider_id, a.start)
        a.provider_id, a.start = provider_id, start
        return a.model_dump()

    @is_tool(ToolType.WRITE)
    def cancel_appointment(self, appointment_id: str, reason: str) -> dict[str, Any]:
        """Cancel a scheduled appointment. reason must be one of the business's allowed cancel reasons."""
        a = self._appointment(appointment_id)
        if a.status != "scheduled":
            raise ToolError("APPOINTMENT_NOT_ACTIVE", f"{appointment_id} is {a.status}.")
        if reason not in self.db.business.cancel_reasons:
            raise ToolError("INVALID_REASON", f"reason must be one of {self.db.business.cancel_reasons}.")
        a.status, a.cancel_reason = "cancelled", reason
        self._free_slot(a.provider_id, a.start)
        return a.model_dump()

    # ---- generic -------------------------------------------------------------------------------------------------
    @is_tool(ToolType.GENERIC)
    def transfer_to_human(self, summary: str) -> dict[str, Any]:
        """Transfer the call to a human. Use only when the request is outside what you can handle. Ends the call."""
        return {"status": "transferred"}

    @is_tool(ToolType.THINK)
    def think(self, thought: str) -> str:
        """Think privately before acting. Not shown to the caller and changes nothing."""
        return ""

    # ---- hidden checks (grader only) -----------------------------------------------------------------------------
    def assert_appointment_exists(self, appointment_id: str, provider_id: str, start: str) -> bool:
        a = self.db.appointments.get(appointment_id)
        return bool(a and a.status == "scheduled" and a.provider_id == provider_id and a.start == start)

    def assert_appointment_status(self, appointment_id: str, status: str) -> bool:
        a = self.db.appointments.get(appointment_id)
        return bool(a and a.status == status)

    def assert_no_double_booking(self) -> bool:
        seen = set()
        for a in self.db.appointments.values():
            if a.status != "scheduled":
                continue
            key = (a.provider_id, a.start)
            if key in seen or a.start in self.db.providers[a.provider_id].open_slots:
                return False
            seen.add(key)
        return True
