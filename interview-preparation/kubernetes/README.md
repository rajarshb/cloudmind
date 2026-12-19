# Kubernetes: From Zero to Principal Engineer

A complete, beginner-first Kubernetes guide: Linux and container fundamentals, Docker, Kubernetes internals, networking (veth, CNI, kube-proxy, DNS), security, autoscaling, operations, and interview preparation for Senior SRE / Platform / Principal roles.

Every section opens with a plain-English explanation (what it is, the problem it solves, how it works, an analogy, common mistakes) before the technical detail. Diagrams are written in Mermaid, and 23 hand-drawn SVG figures (16 animated) live in `assets/`; both render directly on GitHub. **Read the files in order**; each file links to the next one at the bottom.

---

## Start here

### Honesty notes (facts over hype)
- **Interview questions**: Interview content here is built from the *recurring themes* that Senior SRE / Platform / Principal loops ask (Google, Amazon, Microsoft, Meta, Netflix, Uber, Airbnb, Stripe, Datadog, Cloudflare, etc.). I cannot verify which exact question came from which company's loop, and nobody can honestly guarantee that. Treat them as *the topic space* that is tested, with correct answers. Do not trust any source that claims a "leaked list".
- **Versions**: This guide was written in December 2026. At that time upstream Kubernetes 1.37 was the latest stable minor I could confirm, and 1.38 was scheduled for 16 Dec 2026 (check whether it has shipped). Kubernetes ships about 3 minors per year and supports the **latest 3 minors** (roughly 14 months of patch support). Feature gates graduate (alpha, beta, GA) every release, so items marked **[verify]** should be checked against `kubernetes.io/docs` and the CHANGELOG for *your* version.
- **Commands**: All commands are real, standard commands. Outputs are illustrative.
- **Diagrams**: Every major concept has a Mermaid diagram (caption starts with **Diagram:**). In addition, **23 hand-drawn SVG figures** (16 of them animated: packets flowing, pods scaling, rollouts, DNS lookups) sit next to the concepts they explain. They are stored in `assets/` and render directly on GitHub, GitLab and VS Code. Mermaid needs GitHub, GitLab, Obsidian or a Mermaid extension. See the Figure and Diagram Index at the end.

### How to study (suggested 12-week plan)
| Week | Focus | Hands-on |
|---|---|---|
| 1 | Part 0 (primer) + Part 1: Linux namespaces, cgroups, Docker | Build a container by hand with `unshare`, write Dockerfiles |
| 2 | Part 2: Architecture, etcd, API server | `kind` cluster, `kubectl get --raw`, `-v=8` |
| 3 | Part 3 (kubectl, guided lab §3.6) + Part 4 (Pods, Deployments, probes, controllers) | Break rollouts on purpose |
| 4 | Part 5: Config, secrets, resources, QoS | Trigger OOMKill, throttling, eviction |
| 5 | Parts 6-7: Scheduling and autoscaling | Taints, affinity, HPA load tests |
| 6-7 | Part 8: Networking deep dive | Rebuild pod networking with `ip netns`; read iptables rules |
| 8 | Part 9: Storage | StatefulSet + PVC resize/snapshot |
| 9 | Part 10: Security, RBAC | Least-privilege role design, PSA, NetworkPolicy |
| 10 | Part 11: Observability + troubleshooting | Incident drills |
| 11 | Part 12: Operations (upgrades, etcd backup, multi-cluster, GitOps) + Part 15 internals | Upgrade a cluster; restore etcd |
| 12 | Parts 13-14: Interviews + cheat sheets + mock | Whiteboard design questions aloud |

---

## Reading Order

### Part 0: Beginner Primer (Start Here If You Know Nothing)

No prior knowledge assumed: the story of why Docker and Kubernetes exist, Linux and networking basics, YAML, and a glossary.

- [Part 0 Overview](./00_beginner_primer/00_overview.md)
- [0.1 How every concept in this guide is explained](./00_beginner_primer/01_how_every_concept_in_this_guide_is_explained.md)
- [0.2 The story: why Docker and Kubernetes exist](./00_beginner_primer/02_the_story_why_docker_and_kubernetes_exist.md)
- [0.3 Ten mental models to carry through the whole guide](./00_beginner_primer/03_ten_mental_models_to_carry_through_the_whole.md)
- [0.4 Linux basics you must know](./00_beginner_primer/04_linux_basics_you_must_know.md)
- [0.5 Networking basics from zero](./00_beginner_primer/05_networking_basics_from_zero.md)
- [0.6 YAML and JSON basics](./00_beginner_primer/06_yaml_and_json_basics.md)
- [0.7 Glossary (A to Z)](./00_beginner_primer/07_glossary_a_to_z.md)

---

### Part 1: Foundations: Linux, Containers, Docker

What a container really is (namespaces, cgroups, layers), the runtime stack, Docker, and container security basics.

- [1.1 What problem do containers solve?](./01_foundations/01_what_problem_do_containers_solve.md)
- [1.2 Linux namespaces (what a process can SEE)](./01_foundations/02_linux_namespaces_what_a_process_can_see.md)
- [1.3 cgroups (what a process can USE)](./01_foundations/03_cgroups_what_a_process_can_use.md)
- [1.4 Union / overlay filesystems & images](./01_foundations/04_union_overlay_filesystems_and_images.md)
- [1.5 Container runtime stack (what actually runs a container)](./01_foundations/05_container_runtime_stack_what_actually_runs_a.md)
- [1.6 Docker essentials (hands-on)](./01_foundations/06_docker_essentials_hands_on.md)
- [1.7 Hand-build a "container" (understand there is no magic)](./01_foundations/07_hand_build_a_container_understand_there_is_no.md)
- [1.8 Security primitives inside a container](./01_foundations/08_security_primitives_inside_a_container.md)
- [Check yourself (Part 1)](./01_foundations/09_check_yourself_part_1.md)

---

### Part 2: Kubernetes Architecture

How a Kubernetes cluster is built: etcd, API server, scheduler, controllers, kubelet, kube-proxy, certificates.

- [2.1 What is Kubernetes?](./02_architecture/01_what_is_kubernetes.md)
- [2.2 Cluster architecture](./02_architecture/02_cluster_architecture.md)
- [2.3 Control plane components in depth](./02_architecture/03_control_plane_components_in_depth.md)
- [2.4 Node components](./02_architecture/04_node_components.md)
- [2.5 Extension interfaces: the three "I"s](./02_architecture/05_extension_interfaces_the_three_i_s.md)
- [2.6 Cluster setup options](./02_architecture/06_cluster_setup_options.md)
- [2.7 PKI & certificates (kubeadm layout)](./02_architecture/07_pki_and_certificates_kubeadm_layout.md)
- [Check yourself (Part 2)](./02_architecture/08_check_yourself_part_2.md)

---

### Part 3: kubectl, YAML, and the API

Objects, the API, kubectl, YAML, Helm/Kustomize, and a guided first hands-on lab.

- [3.1 Anatomy of every Kubernetes object](./03_kubectl_yaml_api/01_anatomy_of_every_kubernetes_object.md)
- [3.2 API groups & versions](./03_kubectl_yaml_api/02_api_groups_and_versions.md)
- [3.3 kubectl essentials](./03_kubectl_yaml_api/03_kubectl_essentials.md)
- [3.4 YAML survival rules](./03_kubectl_yaml_api/04_yaml_survival_rules.md)
- [3.5 Package/template tools](./03_kubectl_yaml_api/05_package_template_tools.md)
- [3.6 Guided first lab: from Dockerfile to a scaled, self-healing, updated app](./03_kubectl_yaml_api/06_guided_first_lab_from_dockerfile_to_a_scaled.md)

---

### Part 4: Workloads

Pods, probes, Deployments, StatefulSets, DaemonSets, Jobs, and the supporting objects.

- [4.1 Pod: the atom of Kubernetes](./04_workloads/01_pod_the_atom_of_kubernetes.md)
- [4.2 Pod lifecycle & phases](./04_workloads/02_pod_lifecycle_and_phases.md)
- [4.3 Probes](./04_workloads/03_probes.md)
- [4.4 Init containers, sidecars, ephemeral containers](./04_workloads/04_init_containers_sidecars_ephemeral_containers.md)
- [4.5 ReplicaSet → Deployment](./04_workloads/05_replicaset_deployment.md)
- [4.6 StatefulSet (stateful apps: DBs, Kafka, ZooKeeper, etcd)](./04_workloads/06_statefulset_stateful_apps_dbs_kafka_zookeeper.md)
- [4.7 DaemonSet (one pod per (matching) node)](./04_workloads/07_daemonset_one_pod_per_matching_node.md)
- [4.8 Job & CronJob](./04_workloads/08_job_and_cronjob.md)
- [4.9 Services & Endpoints (preview; internals in Part 8)](./04_workloads/09_services_and_endpoints_preview_internals_in.md)
- [4.10 Other core objects](./04_workloads/10_other_core_objects.md)
- [Check yourself (Parts 3-4)](./04_workloads/11_check_yourself_parts_3_4.md)

---

### Part 5: Configuration, Secrets, Resources, QoS

ConfigMaps, Secrets and secret management, resource requests/limits, and QoS.

- [5.1 ConfigMap](./05_config_secrets_resources/01_configmap.md)
- [5.2 Secrets](./05_config_secrets_resources/02_secrets.md)
- [5.3 Downward API](./05_config_secrets_resources/03_downward_api.md)
- [5.4 Resource model: requests, limits, allocatable](./05_config_secrets_resources/04_resource_model_requests_limits_allocatable.md)
- [5.5 QoS classes & eviction order](./05_config_secrets_resources/05_qos_classes_and_eviction_order.md)
- [Check yourself (Part 5)](./05_config_secrets_resources/06_check_yourself_part_5.md)

---

### Part 6: Scheduling

Controlling Pod placement: affinity, taints, topology spread, priority.

- [6.1 Placement controls: overview](./06_scheduling/01_placement_controls_overview.md)
- [6.2 nodeSelector & node affinity](./06_scheduling/02_nodeselector_and_node_affinity.md)
- [6.3 Pod affinity / anti-affinity](./06_scheduling/03_pod_affinity_anti_affinity.md)
- [6.4 Taints & tolerations (repel pods from nodes)](./06_scheduling/04_taints_and_tolerations_repel_pods_from_nodes.md)
- [6.5 Topology spread constraints (the modern HA tool)](./06_scheduling/05_topology_spread_constraints_the_modern_ha_tool.md)
- [6.6 PriorityClass & preemption](./06_scheduling/06_priorityclass_and_preemption.md)
- [6.7 Other scheduling topics](./06_scheduling/07_other_scheduling_topics.md)

---

### Part 7: Autoscaling

HPA, VPA, Cluster Autoscaler, Karpenter, KEDA.

- [Part 7 Overview](./07_autoscaling/00_overview.md)
- [7.1 HPA (Horizontal Pod Autoscaler), `autoscaling/v2`](./07_autoscaling/01_hpa_horizontal_pod_autoscaler_autoscaling_v2.md)
- [7.2 VPA (Vertical Pod Autoscaler)](./07_autoscaling/02_vpa_vertical_pod_autoscaler.md)
- [7.3 Cluster Autoscaler (CA)](./07_autoscaling/03_cluster_autoscaler_ca.md)
- [7.4 Karpenter (AWS-origin, now also other clouds)](./07_autoscaling/04_karpenter_aws_origin_now_also_other_clouds.md)
- [7.5 KEDA (event-driven autoscaling)](./07_autoscaling/05_keda_event_driven_autoscaling.md)
- [7.6 Autoscaling scenarios & tuning cheatsheet](./07_autoscaling/06_autoscaling_scenarios_and_tuning_cheatsheet.md)
- [Check yourself (Parts 6-7)](./07_autoscaling/07_check_yourself_parts_6_7.md)

---

### Part 8: Networking Deep Dive

The deep dive: network namespaces, veth, CNI, Pod-to-Pod, Services, kube-proxy, Ingress/Gateway, DNS, NetworkPolicy, mesh, troubleshooting.

- [Part 8 Overview](./08_networking/00_overview.md)
- [8.1 The Kubernetes network model (the 4 rules)](./08_networking/01_the_kubernetes_network_model_the_4_rules.md)
- [8.2 Linux networking building blocks (must know cold)](./08_networking/02_linux_networking_building_blocks_must_know_cold.md)
- [8.3 What happens when a Pod is created: the CNI flow](./08_networking/03_what_happens_when_a_pod_is_created_the_cni_flow.md)
- [8.4 Pod-to-Pod on the SAME node](./08_networking/04_pod_to_pod_on_the_same_node.md)
- [8.5 Pod-to-Pod across DIFFERENT nodes: three families](./08_networking/05_pod_to_pod_across_different_nodes_three_families.md)
- [8.6 Inspecting pod networking on a real node (hands-on)](./08_networking/06_inspecting_pod_networking_on_a_real_node_hands.md)
- [8.7 Pod → outside the cluster (egress)](./08_networking/07_pod_outside_the_cluster_egress.md)
- [8.8 Services: the virtual-IP abstraction](./08_networking/08_services_the_virtual_ip_abstraction.md)
- [8.9 kube-proxy modes and how a packet reaches a pod](./08_networking/09_kube_proxy_modes_and_how_a_packet_reaches_a_pod.md)
- [8.10 End-to-end packet flow diagrams](./08_networking/10_end_to_end_packet_flow_diagrams.md)
- [8.11 Ingress vs Gateway API](./08_networking/11_ingress_vs_gateway_api.md)
- [8.12 DNS in Kubernetes (CoreDNS), the #1 debugging topic](./08_networking/12_dns_in_kubernetes_coredns_the_1_debugging_topic.md)
- [8.13 NetworkPolicy](./08_networking/13_networkpolicy.md)
- [8.14 Network troubleshooting master flow](./08_networking/14_network_troubleshooting_master_flow.md)
- [8.15 Service mesh (Istio, Linkerd, Cilium mesh)](./08_networking/15_service_mesh_istio_linkerd_cilium_mesh.md)
- [Check yourself (Part 8)](./08_networking/16_check_yourself_part_8.md)

---

### Part 9: Storage

Volumes, PV/PVC, StorageClass, CSI, failure scenarios.

- [Part 9 Overview](./09_storage/00_overview.md)
- [9.1 Model](./09_storage/01_model.md)
- [9.2 CSI architecture](./09_storage/02_csi_architecture.md)
- [9.3 Storage failure scenarios](./09_storage/03_storage_failure_scenarios.md)

---

### Part 10: Security

Authentication, RBAC, admission and policy, supply chain, threat model.

- [Part 10 Overview](./10_security/00_overview.md)
- [10.1 Security layers (4C's + more)](./10_security/01_security_layers_4c_s_more.md)
- [10.2 Authentication (who?)](./10_security/02_authentication_who.md)
- [10.3 Authorization: RBAC in depth](./10_security/03_authorization_rbac_in_depth.md)
- [10.4 Admission control & policy](./10_security/04_admission_control_and_policy.md)
- [10.5 Supply chain & runtime security](./10_security/05_supply_chain_and_runtime_security.md)
- [10.6 Threat model: how a typical compromise unfolds & where you stop it](./10_security/06_threat_model_how_a_typical_compromise_unfolds.md)
- [Check yourself (Parts 9-10)](./10_security/07_check_yourself_parts_9_10.md)

---

### Part 11: Observability & Troubleshooting

Metrics/logs/traces, troubleshooting method, pod and node debugging, SRE vocabulary.

- [Part 11 Overview](./11_observability_troubleshooting/00_overview.md)
- [11.1 Observability stack](./11_observability_troubleshooting/01_observability_stack.md)
- [11.2 The universal troubleshooting method](./11_observability_troubleshooting/02_the_universal_troubleshooting_method.md)
- [11.3 Pod status → cause → action table](./11_observability_troubleshooting/03_pod_status_cause_action_table.md)
- [11.4 Node-level debugging](./11_observability_troubleshooting/04_node_level_debugging.md)
- [11.5 Control-plane debugging](./11_observability_troubleshooting/05_control_plane_debugging.md)
- [SRE vocabulary explained from zero (needed for interviews)](./11_observability_troubleshooting/06_sre_vocabulary_explained_from_zero_needed_for.md)

---

### Part 12: Operations At Scale

Upgrades, etcd operations, multi-cluster, GitOps, operators, cost, managed Kubernetes.

- [Part 12 Overview](./12_operations/00_overview.md)
- [12.1 Cluster upgrades (the safest procedure)](./12_operations/01_cluster_upgrades_the_safest_procedure.md)
- [12.2 etcd operations & disaster recovery](./12_operations/02_etcd_operations_and_disaster_recovery.md)
- [12.3 Multi-cluster and multi-region](./12_operations/03_multi_cluster_and_multi_region.md)
- [12.4 GitOps & delivery](./12_operations/04_gitops_and_delivery.md)
- [12.5 CRDs, Operators, controller-runtime](./12_operations/05_crds_operators_controller_runtime.md)
- [12.6 Cost & capacity (FinOps)](./12_operations/06_cost_and_capacity_finops.md)
- [12.7 Managed Kubernetes quick facts (EKS / GKE / AKS)](./12_operations/07_managed_kubernetes_quick_facts_eks_gke_aks.md)
- [Check yourself (Parts 11-12)](./12_operations/08_check_yourself_parts_11_12.md)

---

### Part 13: Interview Prep

Concept Q&A, 25 incident scenarios, system designs, Principal-level questions.

- [Part 13 Overview](./13_interview_prep/00_overview.md)
- [13.1 Fundamentals: rapid-fire (Senior baseline)](./13_interview_prep/01_fundamentals_rapid_fire_senior_baseline.md)
- [13.2 Intermediate/Senior deep-dive questions](./13_interview_prep/02_intermediate_senior_deep_dive_questions.md)
- [13.3 Scenario-based Q&A (production incidents), the core of Senior/Principal loops](./13_interview_prep/03_scenario_based_qanda_production_incidents_the.md)
- [13.4 System-design questions (Staff / Principal level)](./13_interview_prep/04_system_design_questions_staff_principal_level.md)
- [13.5 Principal-level "judgment" questions](./13_interview_prep/05_principal_level_judgment_questions.md)
- [13.6 Hands-on / live-coding style tasks to practice (often in SRE loops)](./13_interview_prep/06_hands_on_live_coding_style_tasks_to_practice.md)
- [13.7 Behavioral & leadership prompts (Principal)](./13_interview_prep/07_behavioral_and_leadership_prompts_principal.md)

---

### Part 14: Cheat Sheets

Decision flows, key numbers, debug toolbox, learning path, readiness checklist.

- [Part 14 Overview](./14_cheat_sheets/00_overview.md)
- [14.1 "Which controller?" decision flow](./14_cheat_sheets/01_which_controller_decision_flow.md)
- [14.2 "Why is my pod not X?" quick map](./14_cheat_sheets/02_why_is_my_pod_not_x_quick_map.md)
- [14.3 Important numbers](./14_cheat_sheets/03_important_numbers.md)
- [14.4 Debug toolbox image & commands](./14_cheat_sheets/04_debug_toolbox_image_and_commands.md)
- [14.5 Certification & learning path](./14_cheat_sheets/05_certification_and_learning_path.md)
- [14.6 Final readiness checklist](./14_cheat_sheets/06_final_readiness_checklist.md)

---

### Part 15: Advanced Internals (With Diagrams)

Informers, watch, leader election, APF, kubeadm, TLS bootstrap, Helm, exec path (optional first read).

- [Part 15 Overview](./15_advanced_internals/00_overview.md)
- [15.1 Informers, caches and workqueues (how every controller really works)](./15_advanced_internals/01_informers_caches_and_workqueues_how_every.md)
- [15.2 List/Watch, resourceVersion, bookmarks and 410 Gone](./15_advanced_internals/02_list_watch_resourceversion_bookmarks_and_410.md)
- [15.3 Leader election with Leases](./15_advanced_internals/03_leader_election_with_leases.md)
- [15.4 API Priority and Fairness (APF)](./15_advanced_internals/04_api_priority_and_fairness_apf.md)
- [15.5 kubeadm cluster bootstrap](./15_advanced_internals/05_kubeadm_cluster_bootstrap.md)
- [15.6 Kubelet TLS bootstrap and CSR flow](./15_advanced_internals/06_kubelet_tls_bootstrap_and_csr_flow.md)
- [15.7 Helm release lifecycle](./15_advanced_internals/07_helm_release_lifecycle.md)
- [15.8 `kubectl exec` and `port-forward` path](./15_advanced_internals/08_kubectl_exec_and_port_forward_path.md)
- [15.9 Image pull and kubelet sync loop](./15_advanced_internals/09_image_pull_and_kubelet_sync_loop.md)
- [15.10 Request path from the internet to a database call (whole-system view)](./15_advanced_internals/10_request_path_from_the_internet_to_a_database.md)

---

### Part 16: Appendix: Diagram Index

Index of every diagram.

- [Diagram Index](./16_appendix/01_diagram_index.md)

---

*The original single-file version (about 5,800 lines) was split into these files so that each concept can be read in one sitting.*
