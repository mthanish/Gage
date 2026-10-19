"""FlyBrain weather simulation endpoints (services/flybrain_sim.py).

POST /api/flybrain/simulate  {start_date, end_date, place?}: score past ERA5-Land weather on the
                             live FlyBrain pipeline; simulated alert, never stored.
GET  /api/flybrain/demo      the most anomalous 7-day window (from the daily scan), scored live.
Both need a signed-in farmer, like the other farm endpoints. Scoring takes seconds on the GPU
(the FlyBrain worker process), so these are plain `def` routes: FastAPI runs them in a thread.
"""
from datetime import date

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from backend.dependencies import get_current_farmer
from backend.models import Farmer
from backend.services import flybrain_sim

router = APIRouter(prefix="/api/flybrain", tags=["flybrain-simulation"])


class SimulateIn(BaseModel):
    start_date: date
    end_date: date
    place: str = "Mandya"


def _run(fn, *args) -> dict:
    try:
        return fn(*args)
    except flybrain_sim.SimulationError as exc:
        raise HTTPException(400, str(exc)) from exc
    except flybrain_sim.SimulationUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/simulate")
def simulate(req: SimulateIn, farmer: Farmer = Depends(get_current_farmer)) -> dict:
    return _run(flybrain_sim.simulate, req.place, req.start_date, req.end_date)


@router.get("/demo")
def demo(place: str | None = None, farmer: Farmer = Depends(get_current_farmer)) -> dict:
    return _run(flybrain_sim.demo_window, place)
