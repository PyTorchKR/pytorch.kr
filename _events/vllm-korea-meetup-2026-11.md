---
uid: vllm-korea-meetup-2026-11
title: 3rd vLLM Korea Meetup
summary: 2026년 하반기 밋업에서 vLLM 엔진의 변화와 오픈소스 기여, 실제 서비스의 추론 최적화 사례를 나눴습니다.
event_date: '2026-11-26'
event_status: held
format: offline
venue: 서울 드림플러스 강남 지하 1층 이벤트홀
group_ids: [vllm-kr]
program: korea-meetup
website_url: https://event-us.kr/vllmkr/event/137780
related_links:
  - kind: recap
    title: 리벨리온의 세션별 후기
    url: https://rebellions.ai/vllm-korea-meetup-h2-2026-building-an-open-ai-inference-ecosystem-together/
sources:
  - https://event-us.kr/vllmkr/event/137780
  - https://discuss.pytorch.kr/t/12396
  - https://rebellions.ai/vllm-korea-meetup-h2-2026-building-an-open-ai-inference-ecosystem-together/
last_verified_at: '2026-12-16'
---

## 연구와 오픈소스 기여

에이전트가 여러 차례 요청을 보낼 때 vLLM이 KV 캐시를 재사용하는 방법을 살펴봤습니다. 연구·오픈소스 트랙에서는 모델의 추론 성능을 검증하는 과정과 vLLM Semantic Router 기여자가 메인테이너로 활동하게 된 경험을 다뤘습니다.

## 서비스 적용 사례

실무 트랙에서는 네이버클라우드가 추측 디코딩을 서비스에 적용한 과정과 당근이 Gemma 4를 서빙하면서 캐시를 관리한 방법을 소개했습니다.
