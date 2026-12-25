---
uid: kvcache-meetup-korea-2026
title: KVCache Meetup Korea
summary: CXL 메모리 확장부터 GPU와 HBM의 병목 분석, RNGD와 LMCache의 KV 캐시 관리까지 살펴봤습니다.
event_date: '2026-09-30'
event_status: held
format: offline
sources:
- https://event-us.kr/pytorchkr/event/133718
- https://discuss.pytorch.kr/t/12285
- https://www.youtube.com/@pytorchkr/videos
venue: 드림플러스 강남 지하 1층
organizers: [PyTorchKR, XCENA]
supporters: [Tensormesh]
website_url: https://event-us.kr/pytorchkr/event/133718
related_links:
  - kind: recap
    title: 메모리 병목과 KV 캐시 최적화를 함께 살펴본 시간
    url: https://discuss.pytorch.kr/t/12285
  - kind: video
    title: 행사 오프닝 영상
    url: https://www.youtube.com/watch?v=F3G4_KSd8Hg
last_verified_at: '2026-12-16'
sessions:
  - uid: cxl
    title: CXL for KVCache
    speakers:
      - {name: 이주호, affiliation: XCENA}
    video: {state: public, youtube_id: DS5Z-DJcEJg}
  - uid: gpu-hbm
    title: Analyzing Utilization of GPU and HBM in LLM Serving Systems
    speakers:
      - {name: 오세진, affiliation: SK하이닉스}
    video: {state: public, youtube_id: NE4b_GNDCtQ}
  - uid: rngd
    title: LLM Inference Engine for RNGD
    speakers:
      - {name: 이동훈, affiliation: FuriosaAI}
    video: {state: public, youtube_id: 3V9rgesRano}
  - uid: lmcache
    title: 'LMCache: An Unified KV Cache Management Layer with Multi-Platform Architecture'
    speakers:
      - {name: Baoloong Mao, affiliation: LMCache}
    video: {state: public, youtube_id: TfBwm3xBTjs}
---

## KVCache와 추론 인프라

언어 모델이 이미 처리한 토큰의 키와 값을 어디에 저장하고 어떻게 재사용할지, 하드웨어와 추론 소프트웨어 양쪽에서 살펴봤습니다. 발표 후에는 연사들과 프리필·디코드 분리와 다중 노드 캐시 관리를 논의했습니다.
