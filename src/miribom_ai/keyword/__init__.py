"""신규 키워드 → 장소 연결

장소 이름이 없는 새 단어("부캉이", "북항 상어")를 찾아 어느 장소 얘기인지 후보를 붙임
1. discover.py  기사 제목에서 평소엔 없던 단어가 급증하면 후보로 뽑음 (규칙 기반 집계, AI 입력 아님)
2. link.py      그 단어 검색이 뜬 날 검색이 같이 급등한 장소 = 1순위 근거, 기사 동시 출현 = 보조 근거
3. 관리자 확인  자동 확정 없음. 승인 시각부터 별칭으로 등록 (백엔드)
"""
from miribom_ai.keyword.link import link_keyword, load_pool
from miribom_ai.keyword.discover import new_terms

__all__ = ["link_keyword", "load_pool", "new_terms"]
