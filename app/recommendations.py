"""Transparent, rule-based HR recommendations. Not an ML or generative-AI model."""
from typing import Any
import pandas as pd


def _number(record: dict, *keys: str):
    for key in keys:
        value = record.get(key)
        try:
            if value is not None and str(value).strip() != "":
                return float(value)
        except (TypeError, ValueError):
            pass
    return None


def individual_recommendations(employee: dict[str, Any]) -> list[dict[str, str]]:
    """Generate support-oriented suggestions only from observed employee attributes."""
    recs = []
    satisfaction = _number(employee, "jobsatisfaction", "jobsatisfactionrating", "satisfaction", "satisfactionscore")
    involvement = _number(employee, "jobinvolvement", "jobinvolvementrating")
    work_life = _number(employee, "worklifebalance", "worklifebalancescore")
    years = _number(employee, "yearsatcompany", "tenure", "tenureyears")
    years_promo = _number(employee, "yearssincelastpromotion", "yearssincelastpromotion")
    overtime = str(employee.get("overtime", employee.get("overtimework", ""))).strip().lower()
    travel = str(employee.get("businesstravel", employee.get("travel", ""))).strip().lower()
    if satisfaction is not None and satisfaction <= 2:
        recs.append({"title": "Offer a confidential stay conversation", "reason": f"Job satisfaction is recorded as {satisfaction:g} on the dataset's numeric scale.", "action": "Ask about workload, manager support, growth goals, and what would improve the employee experience. Avoid assuming a single cause."})
    if involvement is not None and involvement <= 2:
        recs.append({"title": "Review role clarity and engagement", "reason": f"Job involvement is recorded as {involvement:g}.", "action": "Discuss decision ownership, meaningful work, and whether the role uses the employee's skills."})
    if work_life is not None and work_life <= 2:
        recs.append({"title": "Review workload and work-life balance", "reason": f"Work-life balance is recorded as {work_life:g}.", "action": "Explore workload, scheduling flexibility, and available wellbeing support with the employee."})
    if overtime in {"yes", "true", "1"}:
        recs.append({"title": "Check sustained overtime", "reason": "The record indicates overtime is Yes.", "action": "Review overtime frequency, staffing coverage, and recovery time with the employee and manager."})
    if years is not None and years >= 3 and years_promo is not None and years_promo >= 3:
        recs.append({"title": "Discuss career progression", "reason": f"The employee has {years:g} years at the company and {years_promo:g} years since the last promotion.", "action": "Review career interests, skills development, and transparent promotion criteria; tenure alone does not establish dissatisfaction."})
    if travel in {"frequently", "frequent"}:
        recs.append({"title": "Check business-travel sustainability", "reason": f"Business travel is recorded as {employee.get('businesstravel')}.", "action": "Ask whether travel frequency is manageable and whether planning or flexibility would help."})
    if not recs:
        recs.append({"title": "Hold a regular development check-in", "reason": "The supplied attributes do not trigger a specific rule-based support suggestion.", "action": "Discuss career goals, feedback, workload, and development opportunities. This is not an attrition-risk finding."})
    return recs


def department_recommendations(summary: pd.DataFrame, total: int, has_attrition: bool) -> list[dict[str, str]]:
    """Create transparent, department-specific actions from observed group metrics.

    These are evidence-led review prompts, not individual predictions or causal claims.
    """
    if summary.empty:
        return [{
            "title": "Department analysis needs more data",
            "reason": "No department summary rows were available to evaluate.",
            "action": "Upload a dataset with a department/group field and enough records to calculate meaningful metrics.",
            "priority": "Insufficient data",
        }]

    valid_groups = summary[summary["employees"].fillna(0) >= 5].copy()
    if valid_groups.empty:
        return [{
            "title": "Collect more department data",
            "reason": "Each department has fewer than five records, so comparisons may be unstable.",
            "action": "Collect more records or combine reporting periods consistently before interpreting department differences.",
            "priority": "Insufficient data",
        }]

    overall_attrition = None
    if has_attrition and "attrition_denominator" in summary.columns:
        denom = float(summary["attrition_denominator"].fillna(0).sum())
        overall_attrition = (float(summary["leavers"].fillna(0).sum()) / denom * 100) if denom else None
    satisfaction_values = summary.get("jobsatisfaction_mean", pd.Series(dtype=float)).dropna()
    overall_satisfaction = float(satisfaction_values.mean()) if not satisfaction_values.empty else None
    overtime_values = summary.get("overtime_rate", pd.Series(dtype=float)).dropna()
    overall_overtime = float(overtime_values.mean()) if not overtime_values.empty else None

    recs: list[dict[str, str]] = []
    for _, row in valid_groups.iterrows():
        name = str(row.get("department", row.get("group", "Department")))
        concerns: list[str] = []
        actions: list[str] = []
        evidence: list[str] = []
        priority = "Low"

        attrition_rate = row.get("attrition_rate")
        if overall_attrition is not None and pd.notna(attrition_rate) and float(attrition_rate) > overall_attrition + 2:
            concerns.append("historical attrition is above the workforce average")
            evidence.append(f"historical attrition is {float(attrition_rate):.1f}% versus {overall_attrition:.1f}% overall")
            actions.append("Review exit-feedback themes and hold confidential stay conversations; check whether the pattern persists across reporting periods.")

        satisfaction = row.get("jobsatisfaction_mean")
        if overall_satisfaction is not None and pd.notna(satisfaction) and float(satisfaction) < overall_satisfaction - 0.25:
            concerns.append("average job satisfaction is below the department comparison average")
            evidence.append(f"mean job satisfaction is {float(satisfaction):.2f} versus {overall_satisfaction:.2f} across departments")
            actions.append("Collect employee feedback and review manager support, role clarity, recognition, and development opportunities.")

        overtime_rate = row.get("overtime_rate")
        if overall_overtime is not None and pd.notna(overtime_rate) and float(overtime_rate) > overall_overtime + 10:
            concerns.append("overtime frequency is above the department comparison average")
            evidence.append(f"overtime is recorded for {float(overtime_rate):.1f}% versus {overall_overtime:.1f}% overall")
            actions.append("Review staffing coverage, workload distribution, and whether overtime is sustained; confirm the pattern with managers and employees.")

        involvement = row.get("jobinvolvement_mean")
        if pd.notna(involvement) and float(involvement) <= 2:
            concerns.append("mean job involvement is low on the supplied scale")
            evidence.append(f"mean job involvement is {float(involvement):.2f}")
            actions.append("Discuss role clarity, employee voice, and opportunities to contribute to team decisions.")

        worklife = row.get("worklifebalance_mean")
        if pd.notna(worklife) and float(worklife) <= 2:
            concerns.append("mean work-life balance is low on the supplied scale")
            evidence.append(f"mean work-life balance is {float(worklife):.2f}")
            actions.append("Review schedules, workload peaks, flexibility, and available wellbeing support.")

        if concerns:
            priority = "High" if len(concerns) >= 2 else "Medium"
            recs.append({
                "title": f"{priority} priority: review {name}",
                "reason": f"{name} has {', '.join(concerns)}. Evidence: " + "; ".join(evidence) + ".",
                "action": " ".join(dict.fromkeys(actions)),
                "priority": priority,
            })
        else:
            recs.append({
                "title": f"Maintain and monitor {name}",
                "reason": "No configured concern threshold was crossed in the available department metrics. This does not prove that no issues exist.",
                "action": "Continue regular employee feedback and monitor the same metrics over time. Review missing data and investigate any concerns raised directly by employees.",
                "priority": "Low",
            })

    # Put departments needing the most follow-up first, without implying a causal or individual risk score.
    order = {"High": 0, "Medium": 1, "Low": 2, "Insufficient data": 3}
    recs.sort(key=lambda item: (order.get(item.get("priority", "Low"), 2), item["title"]))
    return recs
