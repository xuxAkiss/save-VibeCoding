"""Export all 4 VibeResume specialized agents."""

from src.agents.coach_agent import CoachAgent
from src.agents.forensics_agent import ForensicsAgent
from src.agents.job_match_agent import JobMatchAgent
from src.agents.resume_agent import ResumeAgent

__all__ = [
    "ForensicsAgent",
    "JobMatchAgent",
    "CoachAgent",
    "ResumeAgent",
]
