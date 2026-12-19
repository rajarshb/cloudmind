[← Back to index](../README.md)

# Part 13: Interview Prep

## How to use this part (read this first)

You now know the concepts. Interviews test **how you think under pressure**, so practice in this order:

1. **Say the concept simply first.** If you cannot explain it to a beginner in two sentences, you don't own it yet. (Reread the plain-English parts.)
2. **Then go deeper on request.** Layers: *what it is → why it exists → how it works → how it fails → how you'd debug/operate it → trade-offs.*
3. **For scenarios**, use the troubleshooting method (§11.2): scope → recent changes → layers → hypothesis → mitigate → root cause → prevention.
4. **For design questions**, always: clarify requirements and scale → propose architecture → explain trade-offs → failure modes → observability → rollout/rollback → cost.
5. **Use numbers and real examples** (latency, replica counts, quotas, incidents you handled). Seniors are recognized by *specifics and judgment*, not definitions.

**Answer shape that works (the "PREP+" pattern):** *Point* (one-sentence answer) → *Reason* (why) → *Example* (real or concrete) → *Point again* (conclusion) → *+Trade-off/Failure mode* (what a senior adds).

**What the levels mean:**
- **Senior SRE/Platform:** you operate production well, debug fast, know the internals of the common paths.
- **Staff/Principal:** you also **design for failure domains, set standards, quantify trade-offs, reduce organizational risk, and influence many teams.** Expect "what would you change about the system, and how would you roll it out safely across 100 teams?"


> **How interviews at this level work**: Senior = you *operate and debug* production systems fluently. Staff/Principal = you also **design, set direction, quantify trade-offs, manage risk, and influence org-wide**. Always: clarify requirements → state assumptions → propose → trade-offs → failure modes → observability → rollout/rollback → cost.
> Answers below are concise "model answers"; elaborate with real incidents you've handled.

---

[← Previous: Check yourself (Parts 11-12)](../12_operations/08_check_yourself_parts_11_12.md) | [Index](../README.md) | [Next: 13.1 Fundamentals: rapid-fire (Senior baseline) →](../13_interview_prep/01_fundamentals_rapid_fire_senior_baseline.md)
