[← Back to index](../README.md)

# SRE vocabulary explained from zero (needed for interviews)

**Diagram: SLI, SLO, error budget and what you do with it**

```mermaid
flowchart LR
  SLI["SLI: what you measure<br/>e.g. percent of requests OK under 300 ms"] --> SLO["SLO: your target<br/>e.g. 99.9 percent over 30 days"]
  SLO --> EB["Error budget = 100 minus SLO<br/>about 43 minutes per 30 days"]
  EB --> POL{"Budget left?"}
  POL -->|"yes"| GO["Ship faster, take risks"]
  POL -->|"no"| FREEZE["Freeze risky changes<br/>invest in reliability"]
  SLA["SLA: customer contract with penalties<br/>looser than the SLO"] -.-> SLO
```


| Term | Plain English | Example |
|---|---|---|
| **SLI** (Service Level Indicator) | A **measurement** of how well the service is doing | "% of requests answered successfully in under 300 ms" |
| **SLO** (Objective) | The **target** you promise yourself for an SLI | "99.9% of requests succeed over 30 days" |
| **SLA** (Agreement) | A **contract** with customers with penalties if missed | "Credits if availability falls below 99.5%" |
| **Error budget** | How much failure the SLO *allows*: 100% − SLO | 99.9% over 30 days ≈ **43 minutes** of allowed downtime |
| **Burn rate** | How fast you consume the error budget | Burning 10× means you'd exhaust the month's budget in 3 days |
| **Toil** | Repetitive manual operational work that could be automated | Manually restarting Pods each day |
| **MTTR / MTTD** | Mean time to **repair** / **detect** | Time from alert to fix |
| **Postmortem** | A blameless written review after an incident | Timeline, causes, actions |
| **Canary release** | Release to a small % of users first | 5% then 25% then 100% |
| **Blast radius** | How much is affected when something fails | One zone vs the whole company |
| **Chaos engineering** | Deliberately breaking things to test resilience | Kill nodes in a game day |
| **RPO / RTO** | How much **data** you can lose / how long you can be **down** in a disaster | RPO 5 min, RTO 1 h |

**Error budgets in practice:** if you have budget left, you can ship faster; if it's spent, you freeze risky changes and invest in reliability. It turns the argument "reliability vs speed" into a number both product and engineering can discuss.

---

[← Previous: 11.5 Control-plane debugging](../11_observability_troubleshooting/05_control_plane_debugging.md) | [Index](../README.md) | [Next: Part 12 Overview →](../12_operations/00_overview.md)
