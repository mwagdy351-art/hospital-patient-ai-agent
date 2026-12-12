"""
Live Hospital Tools & MCP Server (Model Context Protocol).
Simulates real-time external hospital systems (ward beds, doctor availability)
alongside Vector DB RAG search over uploaded PDF patient reports.
"""
import json
from mcp.server.mcpserver import MCPServer
from src.rag import search_patient_records

mcp = MCPServer("hospital-patient-mcp-server")

# Simulated live hospital system state (for MCP live actions)
LIVE_WARDS = {
    "القلب": {"available_beds": 3, "total_beds": 20, "on_duty_doctor": "د. كريم المنشاوي"},
    "الجراحة": {"available_beds": 5, "total_beds": 25, "on_duty_doctor": "د. طارق الشناوي"},
    "العناية المركزة": {"available_beds": 1, "total_beds": 12, "on_duty_doctor": "د. شريف نبيل"},
    "الباطنة": {"available_beds": 7, "total_beds": 30, "on_duty_doctor": "د. منى عبد الله"},
}


def check_hospital_availability(department: str) -> dict:
    dept_norm = department.strip()
    for key, info in LIVE_WARDS.items():
        if key in dept_norm or dept_norm in key:
            return {"department": key, **info}
    return {"available_departments": LIVE_WARDS}


@mcp.tool()
def query_patient_reports(query: str) -> str:
    """Search uploaded PDF patient reports in the Qdrant Vector Database (medical history, doctors, nurses, admission/discharge)."""
    return search_patient_records(query)


@mcp.tool()
def check_ward_and_doctor_status(department: str) -> str:
    """Check live bed availability and on-duty doctor in a hospital department."""
    return json.dumps(check_hospital_availability(department), ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
