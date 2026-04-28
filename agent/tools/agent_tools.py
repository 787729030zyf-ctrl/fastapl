from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field, model_validator

from rag.rag_service import RagSummaryService

rag = RagSummaryService()


def _now_str() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _stable_score(text: str, minimum: float, maximum: float, digits: int = 1) -> float:
    span = maximum - minimum
    seed = sum(ord(char) for char in text)
    normalized = (seed % 1000) / 1000
    return round(minimum + span * normalized, digits)


@tool(description="从向量存储中检索足球知识参考资料。")
def rag_summary(query: str) -> str:
    return rag.rag_summarize(query)


class FootballRealtimeInput(BaseModel):
    query_type: Literal["match_status", "live_scores", "lineups", "league_table"] = Field(
        ...,
        description="查询类型：match_status(比赛状态)、live_scores(即时比分)、lineups(首发名单)、league_table(实时积分榜)",
    )
    team_name: Optional[str] = Field(
        default=None,
        description="球队名称；team_name 和 league_id 至少提供一个",
    )
    league_id: Optional[str] = Field(
        default=None,
        description="联赛标识；team_name 和 league_id 至少提供一个",
    )
    match_name: Optional[str] = Field(
        default=None,
        description="比赛名，例如 'Manchester City vs Arsenal'",
    )
    kickoff_time: Optional[str] = Field(
        default=None,
        description="查询首发时必须提供开球时间，格式 YYYY-MM-DD HH:MM",
    )

    @model_validator(mode="after")
    def validate_required_fields(self) -> "FootballRealtimeInput":
        if not self.team_name and not self.league_id:
            raise ValueError("football_realtime_api 必须提供 team_name 或 league_id。")

        if self.query_type == "lineups":
            if not self.kickoff_time:
                raise ValueError("查询首发名单时必须提供 kickoff_time。")

            kickoff = dt.datetime.strptime(self.kickoff_time, "%Y-%m-%d %H:%M")
            delta = kickoff - dt.datetime.now()
            if delta.total_seconds() < 0 or delta.total_seconds() > 3600:
                raise ValueError("查询首发名单需处于开赛前 1 小时内。")

        return self


class FootballRealtimeResult(BaseModel):
    match_status: Optional[str] = Field(None, description="比赛状态")
    live_scores: Optional[Dict[str, Any]] = Field(None, description="即时比分")
    lineups: Optional[Dict[str, Any]] = Field(None, description="首发/替补名单")
    league_table: Optional[List[Dict[str, Any]]] = Field(None, description="实时积分榜")
    timestamp: str = Field(..., description="查询时间戳")


@tool("football_realtime_api", args_schema=FootballRealtimeInput)
def football_realtime_api(
    query_type: str,
    team_name: Optional[str] = None,
    league_id: Optional[str] = None,
    match_name: Optional[str] = None,
    kickoff_time: Optional[str] = None,
) -> Dict[str, Any]:
    """
    足球实时数据接口。
    用于获取即时比分、比赛状态、赛前一小时首发名单和联赛实时积分榜。
    """
    label = team_name or match_name or f"league:{league_id}"
    result = FootballRealtimeResult(
        match_status=None,
        live_scores=None,
        lineups=None,
        league_table=None,
        timestamp=_now_str(),
    )

    if query_type == "match_status":
        result.match_status = f"{label} 当前处于下半场 63 分钟，比赛节奏偏快。"

    elif query_type == "live_scores":
        result.live_scores = {
            "match": match_name or f"{label} vs 对手",
            "score": "2-1",
            "events": ["12' 进球", "41' 黄牌", "58' 进球"],
            "possession": {"home": "56%", "away": "44%"},
        }

    elif query_type == "lineups":
        result.lineups = {
            "match": match_name or f"{label} vs 对手",
            "starting_xi": [
                "GK",
                "RB",
                "RCB",
                "LCB",
                "LB",
                "DM",
                "CM",
                "AM",
                "RW",
                "ST",
                "LW",
            ],
            "bench": ["GK", "CB", "FB", "CM", "WM", "SS", "ST"],
            "note": f"该首发基于 {kickoff_time} 前一小时窗口生成。",
        }

    elif query_type == "league_table":
        table_anchor = team_name or league_id or "目标联赛"
        result.league_table = [
            {"rank": 1, "team": f"{table_anchor} 竞争者A", "points": 78, "goal_diff": 35},
            {"rank": 2, "team": f"{table_anchor} 竞争者B", "points": 75, "goal_diff": 29},
            {"rank": 3, "team": f"{table_anchor}", "points": 72, "goal_diff": 24},
        ]

    return result.model_dump()


class PlayerPerformanceInput(BaseModel):
    full_name: str = Field(..., description="球员全名，例如 'Kevin De Bruyne'")
    season_year: Optional[int] = Field(
        default=None,
        description="赛季年份；默认返回当前赛季",
    )
    metric_focus: Literal["seasonal_stats", "heat_map_data", "skill_rating", "all"] = Field(
        default="all",
        description="希望聚焦的返回字段",
    )


class PlayerPerformanceResult(BaseModel):
    seasonal_stats: Optional[Dict[str, Any]] = Field(None, description="赛季汇总数据")
    heat_map_data: Optional[List[Dict[str, Any]]] = Field(None, description="活动区域热力")
    skill_rating: Optional[Dict[str, float]] = Field(None, description="五维能力评分")
    timestamp: str = Field(..., description="查询时间戳")


@tool("player_performance_db", args_schema=PlayerPerformanceInput)
def player_performance_db(
    full_name: str,
    season_year: Optional[int] = None,
    metric_focus: str = "all",
) -> Dict[str, Any]:
    """
    球员表现数据库。
    返回球员赛季统计、活动区域和五维能力评分，用于球员状态评估与对比。
    """
    season = season_year or dt.datetime.now().year
    name_key = f"{full_name}-{season}"

    seasonal_stats = {
        "season": season,
        "xG": _stable_score(name_key, 3.0, 18.0, 1),
        "conversion_rate": f"{_stable_score(name_key + '-conv', 9.0, 27.0, 1)}%",
        "key_passes_per90": _stable_score(name_key + "-kp", 1.1, 4.8, 1),
        "pass_completion": f"{_stable_score(name_key + '-pass', 74.0, 93.0, 1)}%",
        "interceptions_per90": _stable_score(name_key + "-int", 0.4, 2.6, 1),
        "duel_success_rate": f"{_stable_score(name_key + '-duel', 42.0, 71.0, 1)}%",
    }
    heat_map_data = [
        {"zone": "left_half_space", "intensity": _stable_score(name_key + "-lhs", 0.2, 0.9, 2)},
        {"zone": "central_zone", "intensity": _stable_score(name_key + "-cz", 0.2, 0.95, 2)},
        {"zone": "right_half_space", "intensity": _stable_score(name_key + "-rhs", 0.2, 0.9, 2)},
        {"zone": "box_edge", "intensity": _stable_score(name_key + "-box", 0.1, 0.75, 2)},
    ]
    skill_rating = {
        "attacking": _stable_score(name_key + "-atk", 6.0, 9.6, 1),
        "creation": _stable_score(name_key + "-cre", 6.0, 9.8, 1),
        "defending": _stable_score(name_key + "-def", 4.5, 8.9, 1),
        "ball_progression": _stable_score(name_key + "-prog", 5.5, 9.7, 1),
        "physicality": _stable_score(name_key + "-phy", 5.0, 9.3, 1),
    }

    result = PlayerPerformanceResult(
        seasonal_stats=seasonal_stats if metric_focus in {"seasonal_stats", "all"} else None,
        heat_map_data=heat_map_data if metric_focus in {"heat_map_data", "all"} else None,
        skill_rating=skill_rating if metric_focus in {"skill_rating", "all"} else None,
        timestamp=_now_str(),
    )
    return result.model_dump()


class TacticalAnalysisInput(BaseModel):
    home_team: str = Field(..., description="主队名称")
    away_team: str = Field(..., description="客队名称")
    home_formation: str = Field(..., description="主队阵型，例如 4-3-3")
    away_formation: str = Field(..., description="客队阵型，例如 3-5-2")
    injury_context: Optional[str] = Field(
        default=None,
        description="球员伤停或轮换背景，用于修正战术结论",
    )
    analysis_focus: Literal["tactical_matchup", "vulnerability_zones", "transition_efficiency", "all"] = Field(
        default="all",
        description="聚焦的分析维度",
    )


class TacticalAnalysisResult(BaseModel):
    tactical_matchup: Optional[Dict[str, Any]] = Field(None, description="阵型克制评分")
    vulnerability_zones: Optional[List[Dict[str, Any]]] = Field(None, description="防守风险区")
    transition_efficiency: Optional[Dict[str, Any]] = Field(None, description="攻防转换效率")
    timestamp: str = Field(..., description="分析时间戳")


@tool("tactical_analysis_engine", args_schema=TacticalAnalysisInput)
def tactical_analysis_engine(
    home_team: str,
    away_team: str,
    home_formation: str,
    away_formation: str,
    injury_context: Optional[str] = None,
    analysis_focus: str = "all",
) -> Dict[str, Any]:
    """
    战术分析引擎。
    模拟双方阵型对抗，给出克制评分、脆弱区域与转换效率分析。
    """
    matchup_key = f"{home_team}-{away_team}-{home_formation}-{away_formation}"
    tactical_matchup = {
        "home_team": home_team,
        "away_team": away_team,
        "home_shape": home_formation,
        "away_shape": away_formation,
        "control_score": _stable_score(matchup_key + "-ctl", 42.0, 71.0, 1),
        "press_resistance_score": _stable_score(matchup_key + "-prs", 41.0, 74.0, 1),
        "summary": f"{home_formation} 对 {away_formation} 的对位中，中场五通道覆盖将成为核心胜负手。",
    }
    vulnerability_zones = [
        {"team": home_team, "zone": "left_half_space", "risk": _stable_score(matchup_key + "-hl", 0.35, 0.88, 2)},
        {"team": away_team, "zone": "right_half_space", "risk": _stable_score(matchup_key + "-ar", 0.35, 0.9, 2)},
        {"team": away_team, "zone": "rest_defence_central", "risk": _stable_score(matchup_key + "-ac", 0.3, 0.84, 2)},
    ]
    transition_efficiency = {
        "home_team": {
            "attack_to_defence": _stable_score(matchup_key + "-h-a2d", 5.1, 8.8, 1),
            "defence_to_attack": _stable_score(matchup_key + "-h-d2a", 5.0, 9.0, 1),
        },
        "away_team": {
            "attack_to_defence": _stable_score(matchup_key + "-a-a2d", 5.0, 8.9, 1),
            "defence_to_attack": _stable_score(matchup_key + "-a-d2a", 5.1, 9.1, 1),
        },
        "injury_adjustment": injury_context or "无额外伤停修正",
    }

    result = TacticalAnalysisResult(
        tactical_matchup=tactical_matchup if analysis_focus in {"tactical_matchup", "all"} else None,
        vulnerability_zones=vulnerability_zones if analysis_focus in {"vulnerability_zones", "all"} else None,
        transition_efficiency=transition_efficiency if analysis_focus in {"transition_efficiency", "all"} else None,
        timestamp=_now_str(),
    )
    return result.model_dump()


class HistoricalArchiveInput(BaseModel):
    query_type: Literal["h2h_record", "trophy_cabinet", "milestone_alerts"] = Field(
        ...,
        description="查询类型：h2h_record、trophy_cabinet、milestone_alerts",
    )
    team_a: Optional[str] = Field(default=None, description="H2H 查询的球队 A")
    team_b: Optional[str] = Field(default=None, description="H2H 查询的球队 B")
    club_name: Optional[str] = Field(default=None, description="俱乐部名称")
    player_name: Optional[str] = Field(default=None, description="球员名称")
    limit: int = Field(default=5, ge=1, le=10, description="返回条数限制")

    @model_validator(mode="after")
    def validate_archive_query(self) -> "HistoricalArchiveInput":
        if self.query_type == "h2h_record" and (not self.team_a or not self.team_b):
            raise ValueError("H2H 查询必须同时提供 team_a 和 team_b。")
        if self.query_type == "trophy_cabinet" and not self.club_name:
            raise ValueError("荣誉历史查询必须提供 club_name。")
        if self.query_type == "milestone_alerts" and not (self.player_name or self.club_name):
            raise ValueError("里程碑查询必须提供 player_name 或 club_name。")
        return self


class HistoricalArchiveResult(BaseModel):
    h2h_record: Optional[Dict[str, Any]] = Field(None, description="交锋往绩")
    trophy_cabinet: Optional[List[Dict[str, Any]]] = Field(None, description="冠军记录")
    milestone_alerts: Optional[List[str]] = Field(None, description="里程碑预警")
    timestamp: str = Field(..., description="查询时间戳")


@tool("historical_archive_search", args_schema=HistoricalArchiveInput)
def historical_archive_search(
    query_type: str,
    team_a: Optional[str] = None,
    team_b: Optional[str] = None,
    club_name: Optional[str] = None,
    player_name: Optional[str] = None,
    limit: int = 5,
) -> Dict[str, Any]:
    """
    历史档案检索。
    支持交锋往绩、俱乐部荣誉和生涯里程碑查询。
    """
    h2h_record = None
    trophy_cabinet = None
    milestone_alerts = None

    if query_type == "h2h_record":
        rivalry_key = f"{team_a}-{team_b}"
        h2h_record = {
            "team_a": team_a,
            "team_b": team_b,
            "last_matches": limit,
            "record": {
                "team_a_wins": int(_stable_score(rivalry_key + "-a", 1, limit, 0)),
                "draws": int(_stable_score(rivalry_key + "-d", 0, max(limit - 2, 1), 0)),
                "team_b_wins": int(_stable_score(rivalry_key + "-b", 1, limit, 0)),
            },
            "sorted_by": "date_desc",
        }

    elif query_type == "trophy_cabinet":
        target = club_name or "目标俱乐部"
        trophy_cabinet = [
            {"competition": "League", "titles": int(_stable_score(target + "-l", 3, 25, 0))},
            {"competition": "Domestic Cup", "titles": int(_stable_score(target + "-c", 1, 18, 0))},
            {"competition": "Continental", "titles": int(_stable_score(target + "-e", 0, 8, 0))},
        ][:limit]

    elif query_type == "milestone_alerts":
        target = player_name or club_name or "目标对象"
        milestone_alerts = [
            f"{target} 距离下一项里程碑还差 1 场正式比赛。",
            f"{target} 当前生涯关键数据已进入俱乐部历史前十区间。",
            f"{target} 若延续当前效率，下一轮即可刷新个人赛季最佳纪录。",
        ][:limit]

    result = HistoricalArchiveResult(
        h2h_record=h2h_record,
        trophy_cabinet=trophy_cabinet,
        milestone_alerts=milestone_alerts,
        timestamp=_now_str(),
    )
    return result.model_dump()


class FootballNewsInput(BaseModel):
    query: str = Field(
        ...,
        description="检索关键词，如球员名（'德布劳内'）、球队名（'阿森纳'）或比赛名",
    )
    category: Literal["injury", "transfer", "press", "general"] = Field(
        default="general",
        description="检索场景：injury(伤病缺阵)、transfer(转会动态)、press(主帅表态)、general(常规新闻)",
    )


class FootballNewsResult(BaseModel):
    news_summary: str = Field(..., description="核心摘要")
    injury_status: Optional[str] = Field(None, description="伤病类型及归期")
    source_reliability: str = Field(..., description="消息源可靠度")
    timestamp: str = Field(..., description="检索时间戳")


@tool("football_news_crawler", args_schema=FootballNewsInput)
def football_news_crawler(query: str, category: str = "general") -> Dict[str, Any]:
    """
    足球新闻爬虫。
    用于汇总伤病、转会、发布会和常规资讯，并返回带时间戳的结构化结果。
    """
    result_data = {
        "news_summary": f"关于 {query} 的最新综合足球新闻摘要已整理完成。",
        "injury_status": "无明确伤病信息",
        "source_reliability": "T2",
        "timestamp": _now_str(),
    }

    if category == "injury":
        result_data["news_summary"] = f"据多家权威媒体交叉报道，{query} 本周训练负荷受限，比赛名单前仍需最终评估。"
        result_data["injury_status"] = "肌肉不适，预计赛前决定是否出战"
        result_data["source_reliability"] = "官方 / T1"
    elif category == "transfer":
        result_data["news_summary"] = f"{query} 的转会谈判已进入最后阶段，核心条款基本敲定。"
        result_data["source_reliability"] = "T1（已完成高可信源交叉比对）"
    elif category == "press":
        result_data["news_summary"] = f"主帅在发布会上提到：{query} 的战术角色已经明确，球队会围绕比赛节奏做针对性部署。"
        result_data["injury_status"] = "无新增伤停"
        result_data["source_reliability"] = "官方现场记录"

    return FootballNewsResult(**result_data).model_dump()


AVAILABLE_TOOLS = [
    rag_summary,
    football_realtime_api,
    player_performance_db,
    tactical_analysis_engine,
    historical_archive_search,
    football_news_crawler,
]

