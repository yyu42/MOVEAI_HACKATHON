import re
from pathlib import Path
from typing import Optional, Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel


app = FastAPI(
    title="PalletFlow TGNet-Voice Fusion Engine",
    description="현장 기사 제보를 기존 수급 예측에 결합해 실시간으로 보정하는 PalletFlow MVP"
)


# ============================================================
# 1. Mock Grid Database
# ============================================================

GRID_DATABASE: Dict[str, dict] = {
    "Grid_23_17": {
        "center_name": "평택 물류단지 A",
        "base_demand": 28,
        "base_supply": 35,
        "uncertainty_index": 0.30,
        "base_b2b_fee": 80000,
    },

    "Grid_23_18": {
        "center_name": "평택 물류단지 B",
        "base_demand": 40,
        "base_supply": 32,
        "uncertainty_index": 0.40,
        "base_b2b_fee": 85000,
    },

    "Grid_23_19": {
        "center_name": "평택 물류단지 C",
        "base_demand": 46,
        "base_supply": 25,
        "uncertainty_index": 0.55,
        "base_b2b_fee": 90000,
    },

    "Grid_24_17": {
        "center_name": "평택 서부 Hub",
        "base_demand": 32,
        "base_supply": 34,
        "uncertainty_index": 0.25,
        "base_b2b_fee": 80000,
    },

    "Grid_24_18": {
        "center_name": "평택 물류단지 Sector B",
        "base_demand": 50,
        "base_supply": 20,
        "uncertainty_index": 0.65,
        "base_b2b_fee": 100000,
    },

    "Grid_24_19": {
        "center_name": "평택 동부 Hub",
        "base_demand": 44,
        "base_supply": 29,
        "uncertainty_index": 0.45,
        "base_b2b_fee": 90000,
    },

    "Grid_25_17": {
        "center_name": "안성 물류센터 A",
        "base_demand": 24,
        "base_supply": 38,
        "uncertainty_index": 0.20,
        "base_b2b_fee": 75000,
    },

    "Grid_25_18": {
        "center_name": "안성 물류센터 B",
        "base_demand": 38,
        "base_supply": 31,
        "uncertainty_index": 0.35,
        "base_b2b_fee": 80000,
    },

    "Grid_25_19": {
        "center_name": "안성 물류센터 C",
        "base_demand": 55,
        "base_supply": 18,
        "uncertainty_index": 0.70,
        "base_b2b_fee": 105000,
    },
}
# ============================================================
# Empty Truck Pool for Recovery Matching
# ============================================================

EMPTY_TRUCKS = [
    {
        "truck_id": "EMPTY_TRUCK_07",
        "current_grid": "Grid_25_17",
        "capacity_pallets": 12,
        "route_match_score": 0.92,
        "available": True,
    },
    {
        "truck_id": "EMPTY_TRUCK_12",
        "current_grid": "Grid_24_19",
        "capacity_pallets": 8,
        "route_match_score": 0.84,
        "available": True,
    },
    {
        "truck_id": "EMPTY_TRUCK_21",
        "current_grid": "Grid_23_18",
        "capacity_pallets": 15,
        "route_match_score": 0.76,
        "available": True,
    },
]

def get_grid_position(grid_id: str):
    parts = grid_id.split("_")

    row = int(parts[1])
    col = int(parts[2])

    return row, col


def recommend_empty_truck(
    target_grid_id: str,
    corrected_shortage_ratio: float
):
    target_row, target_col = get_grid_position(target_grid_id)

    candidates = []

    for truck in EMPTY_TRUCKS:

        if not truck["available"]:
            continue

        truck_row, truck_col = get_grid_position(
            truck["current_grid"]
        )

        grid_distance = (
            abs(target_row - truck_row)
            + abs(target_col - truck_col)
        )

        # MVP용 Grid → km 환산
        distance_km = round(
            max(1.0, grid_distance * 2.0),
            1
        )

        # 거리와 복귀 동선 적합도를 함께 고려
        matching_score = (
            truck["route_match_score"]
            - (distance_km * 0.03)
        )

        candidates.append({
            **truck,
            "distance_km": distance_km,
            "matching_score": matching_score,
        })

    if not candidates:
        return None

    best_truck = max(
        candidates,
        key=lambda x: x["matching_score"]
    )

    # 부족률이 높을수록 회수 인센티브 상승
    recovery_reward = int(
        5000
        + corrected_shortage_ratio * 15000
        + best_truck["distance_km"] * 500
    )

    return {
        "truck_id": best_truck["truck_id"],
        "distance_km": best_truck["distance_km"],
        "capacity_pallets": best_truck["capacity_pallets"],
        "route_match_score": round(
            best_truck["route_match_score"],
            2
        ),
        "recovery_reward": recovery_reward,
    }

# ============================================================
# 2. Natural-language field extraction
# ============================================================

def parse_spoken_text(spoken_text: str):
    """
    MVP용 규칙 기반 현장정보 추출기.
    향후 STT + LLM 기반 구조화 파이프라인으로 확장 가능.
    """

    text = spoken_text.strip()

    reported_delay_minutes = 0
    dock_issue_flag = False
    pallet_available_count = 0

    # 지연시간 추출: "40분", "10분" 등
    delay_match = re.search(r"(\d+)\s*분", text)
    if delay_match:
        reported_delay_minutes = int(delay_match.group(1))

    # 도크/리프트 장애 감지
    dock_keywords = [
        "도크 고장",
        "도크가 고장",
        "리프트 고장",
        "리프트가 고장",
    ]

    if any(keyword in text for keyword in dock_keywords):
        dock_issue_flag = True

    # 팔레트 수량 추출: "팔레트 10개", "팔레트 5개"
    pallet_match = re.search(r"팔레트\s*(\d+)\s*개", text)
    if pallet_match:
        pallet_available_count = int(pallet_match.group(1))

    return {
        "reported_delay_minutes": reported_delay_minutes,
        "dock_issue_flag": dock_issue_flag,
        "pallet_available_count": pallet_available_count,
    }


# ============================================================
# 3. API Models
# ============================================================

class VoiceInflowData(BaseModel):
    driver_id: str
    grid_id: str
    spoken_text: str

    reported_delay_minutes: Optional[int] = 0
    dock_issue_flag: bool = False
    pallet_available_count: Optional[int] = 0


class FusionPredictionResult(BaseModel):
    grid_id: str

    extracted_delay_minutes: int
    extracted_dock_issue: bool
    extracted_pallet_count: int

    original_shortage_ratio: float
    corrected_shortage_ratio: float
    uncertainty_reduced: float
    driver_yield_reward: int
    system_action: str

    recommended_truck_id: Optional[str] = None
    recommended_truck_distance_km: Optional[float] = None
    recommended_capacity_pallets: Optional[int] = None
    recovery_reward: Optional[int] = None

# ============================================================
# 4. Fusion Logic
# ============================================================

def calculate_tgnet_fusion(grid_data: dict, voice_data: VoiceInflowData):
    """
    기존 TGNet 수급 예측에 현장 제보를 반영하여
    수급 부족률, 불확실성 감소, 기사 데이터 기여 보상을 계산.
    """

    base_demand = grid_data["base_demand"]
    base_supply = grid_data["base_supply"]
    initial_uncertainty = grid_data["uncertainty_index"]

    # 기존 수급 부족률
    original_shortage = max(
        0.0,
        (base_demand - base_supply) / base_demand
    )

    # 현장 제보 반영
    corrected_supply = base_supply

    # 도크 장애 또는 30분 초과 지연 → 가용 공급 50% 감소
    if (
        voice_data.dock_issue_flag
        or voice_data.reported_delay_minutes > 30
    ):
        corrected_supply = max(
            1,
            int(base_supply * 0.5)
        )

    # 가용 팔레트 정보 → 공급 여건 개선
    if voice_data.pallet_available_count > 0:
        corrected_supply += voice_data.pallet_available_count

    corrected_shortage = max(
        0.0,
        (base_demand - corrected_supply) / base_demand
    )

    # 현장정보의 구체성에 따른 불확실성 감소
    if (
        voice_data.dock_issue_flag
        and voice_data.reported_delay_minutes >= 30
    ):
        final_uncertainty = 0.05

    elif voice_data.reported_delay_minutes >= 10:
        final_uncertainty = 0.35

    elif voice_data.pallet_available_count > 0:
        final_uncertainty = 0.25

    else:
        final_uncertainty = initial_uncertainty

    uncertainty_reduced = max(
        0.0,
        initial_uncertainty - final_uncertainty
    )

    # 기사 데이터 기여 보상
    base_fee = grid_data["base_b2b_fee"]
    yield_share_rate = 0.15

    driver_reward = int(
        base_fee
        * yield_share_rate
        * uncertainty_reduced
        * (1 + corrected_shortage)
    )

    # 시스템 대응
    if corrected_shortage > 0.6:
        action = (
            "CRITICAL_SHORTAGE: "
            "우회 배차 권고 및 동적 인센티브 가동"
        )
    else:
        action = "STABLE: 정상 관제 유지"

    return {
        "original_shortage_ratio": round(original_shortage, 3),
        "corrected_shortage_ratio": round(corrected_shortage, 3),
        "uncertainty_reduced": round(uncertainty_reduced, 3),
        "driver_yield_reward": driver_reward,
        "system_action": action,
    }


# ============================================================
# 5. API Endpoint
# ============================================================

@app.post(
    "/api/v1/fusion/predict",
    response_model=FusionPredictionResult
)
async def process_voice_and_predict_grid(data: VoiceInflowData):

    parsed = parse_spoken_text(data.spoken_text)

    data.reported_delay_minutes = parsed["reported_delay_minutes"]
    data.dock_issue_flag = parsed["dock_issue_flag"]
    data.pallet_available_count = parsed["pallet_available_count"]

    if data.grid_id not in GRID_DATABASE:
        raise HTTPException(
            status_code=404,
            detail="Grid ID를 찾을 수 없습니다."
        )

    target_grid = GRID_DATABASE[data.grid_id]

    result = calculate_tgnet_fusion(
        target_grid,
        data
    )

    recovery = recommend_empty_truck(
        data.grid_id,
        result["corrected_shortage_ratio"]
    )

    return FusionPredictionResult(
        grid_id=data.grid_id,

        extracted_delay_minutes=data.reported_delay_minutes,
        extracted_dock_issue=data.dock_issue_flag,
        extracted_pallet_count=data.pallet_available_count,

        original_shortage_ratio=result["original_shortage_ratio"],
        corrected_shortage_ratio=result["corrected_shortage_ratio"],
        uncertainty_reduced=result["uncertainty_reduced"],
        driver_yield_reward=result["driver_yield_reward"],
        system_action=result["system_action"],

        recommended_truck_id=(
            recovery["truck_id"] if recovery else None
        ),
        recommended_truck_distance_km=(
            recovery["distance_km"] if recovery else None
        ),
        recommended_capacity_pallets=(
            recovery["capacity_pallets"] if recovery else None
        ),
        recovery_reward=(
            recovery["recovery_reward"] if recovery else None
        ),
    )

# ============================================================
# 6. Frontend
# ============================================================

BASE_DIR = Path(__file__).resolve().parent


@app.get("/")
async def serve_frontend():
    index_path = BASE_DIR / "index.html"

    if not index_path.exists():
        raise HTTPException(
            status_code=404,
            detail="index.html 파일을 찾을 수 없습니다."
        )

    return FileResponse(index_path)


# ============================================================
# 7. Health Check
# ============================================================

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "PalletFlow"
    }

@app.get("/api/v1/grid/heatmap")
async def get_heatmap_data():
    heatmap = []

    for grid_id, grid in GRID_DATABASE.items():
        demand = grid["base_demand"]
        supply = grid["base_supply"]

        # 현재 수급 상태
        shortage_ratio = max(
            0.0,
            (demand - supply) / demand
        )

        surplus_ratio = max(
            0.0,
            (supply - demand) / demand
        )

        # MVP용 30분 후 수요/공급 예측
        forecast_demand = int(demand * 1.10)
        forecast_supply = max(
            1,
            int(supply * 0.95)
        )

        forecast_shortage_ratio = max(
            0.0,
            (forecast_demand - forecast_supply)
            / forecast_demand
        )

        # 현재 대비 30분 후 부족률 변화
        shortage_gradient = (
            forecast_shortage_ratio
            - shortage_ratio
        )

        # 현재 상태 분류
        if shortage_ratio >= 0.6:
            status = "CRITICAL"
        elif shortage_ratio >= 0.3:
            status = "WARNING"
        elif surplus_ratio >= 0.2:
            status = "SURPLUS"
        else:
            status = "STABLE"

        heatmap.append({
            "grid_id": grid_id,
            "center_name": grid["center_name"],
            "demand": demand,
            "supply": supply,
            "shortage_ratio": round(
                shortage_ratio,
                3
            ),
            "uncertainty": grid[
                "uncertainty_index"
            ],
            "status": status,

            "forecast_demand_30m":
                forecast_demand,

            "forecast_supply_30m":
                forecast_supply,

            "forecast_shortage_ratio_30m":
                round(
                    forecast_shortage_ratio,
                    3
                ),

            "shortage_gradient":
                round(
                    shortage_gradient,
                    3
                ),
        })

    return {
        "total_grids": len(heatmap),
        "grids": heatmap
    }