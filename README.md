# Multi-Agent AI Editorial Pipeline for SEO & GEO

An automated, human-in-the-loop content production engine built with **Python, CrewAI, Google Gemini, Serper API, and WordPress REST API**. Designed to scale high-authority, evidence-based organic acquisition while dramatically reducing production time without sacrificing factual accuracy or brand voice.

---

## Business Impact & Growth Strategy

In competitive B2B SaaS markets, generic AI-generated content fails to rank in traditional search engines (SEO) and is rarely cited by generative AI engines (GEO — ChatGPT, Perplexity, Google AI Overviews).

This pipeline was engineered to solve the **speed vs. quality trade-off** in content marketing:
- **90%+ Time Reduction:** Reduced long-form, research-backed article production (1,600–2,000 words) from **~6 hours to ~20 minutes** per post.
- **Information Gain & GEO Readiness:** Every article is built around *query fan-out* (mapping sub-questions AI engines ask), competitor gap analysis, and *answer-first* self-contained paragraphs optimized for LLM citation.
- **Zero Hallucination Governance:** Strict guardrails force agents to cite only retrieved, verified URLs (including peer-reviewed scientific databases like **PubMed** and **SciELO** and official regulatory sources).
- **Automated Internal Linking:** Dynamically queries the WordPress REST API for content published or updated in the last 12 months to build contextual, non-spammy internal link equity.

---

## System Architecture

The workflow uses **3 specialized AI agents** running sequentially with **structured outputs (Pydantic)** and a **Human-in-the-Loop (HITL) approval gate** before writing:

```mermaid
flowchart LR
    A[Topic Input] --> B[WP API: Fetch Last 12m Posts]
    A --> C[Agent 1: Researcher & GEO Strategist]
    C --> D{Human Approval Gate}
    D -->|Approved| E[Agent 2: Senior GEO Writer]
    E --> F[Agent 3: Editor-in-Chief & Linker]
    B --> F
    F --> G[Pydantic Schema Validation]
    G --> H[WordPress Draft via REST API]