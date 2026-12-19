[← Back to index](../README.md)

# 1.6 Docker essentials (hands-on)

**Diagram: What happens on docker run**

```mermaid
sequenceDiagram
  participant U as You
  participant CLI as docker CLI
  participant D as dockerd
  participant C as containerd
  participant R as runc
  participant K as Linux kernel
  U->>CLI: docker run -p 8080:8000 hello:1.0
  CLI->>D: API request
  D->>C: create container
  C->>C: pull image if missing, prepare overlay rootfs
  C->>R: start with the OCI runtime spec
  R->>K: create namespaces and cgroups, exec the process
  K-->>R: process running
  R-->>C: runc exits, container keeps running
  D->>K: publish port 8080 with an iptables DNAT rule
  D-->>CLI: container ID
```


## Understanding Docker (plain English)

**Docker** is a toolset to **build** images, **ship** them via registries, and **run** containers. As a Kubernetes engineer you mostly need to understand the *build* part (Dockerfile) and be able to run a container locally to debug.

**The 5 nouns:**
1. **Dockerfile**: a text recipe saying how to build an image.
2. **Image**: the built, read-only package.
3. **Container**: a running instance of an image.
4. **Registry**: where images are stored/shared.
5. **Volume**: storage that survives the container.

**The workflow in one picture:**
```mermaid
flowchart LR
  DF["Dockerfile<br/>recipe"] -->|"docker build"| IMG["Image<br/>read-only package"]
  IMG -->|"docker push"| REG["Registry"]
  REG -->|"docker pull"| IMG2["Image on another machine"]
  IMG2 -->|"docker run"| C["Container<br/>running process"]
  IMG -->|"docker run"| C
```

### Your first Dockerfile, explained line by line

First the tiny app (`app.py`): a web server that answers with the machine's hostname. (We will reuse it in the guided lab §3.6, where the hostname will visibly change between Pods.)
```python
from http.server import BaseHTTPRequestHandler, HTTPServer
import socket

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(f"Hello from {socket.gethostname()}\n".encode())

HTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
```
Now the Dockerfile that packages it:
```dockerfile
FROM python:3.12-slim      # 1
WORKDIR /app               # 2
COPY app.py .              # 3
EXPOSE 8000                # 4
CMD ["python", "app.py"]   # 5
```
| Line | What it means in plain words |
|---|---|
| `FROM python:3.12-slim` | "Start from an existing image that already has Python 3.12 installed." Every Dockerfile starts from some base image |
| `WORKDIR /app` | "From now on, work in the folder `/app` inside the image (create it if missing)" |
| `COPY app.py .` | "Copy `app.py` from my computer into the current folder (`/app`) in the image." This creates a new layer |
| `EXPOSE 8000` | **Documentation only**: "this app listens on 8000." It does **not** open or publish the port |
| `CMD [...]` | "When someone starts a container from this image, run this command." Written in **exec form** (JSON list) so the app becomes PID 1 and receives signals directly |

Build and run:
```bash
docker build -t hello:1.0 .                 # -t = name:tag.  The dot = "use this folder as build context"
docker run -d --name hello -p 8080:8000 hello:1.0
#            -d = background,  -p HOSTPORT:CONTAINERPORT = publish port
curl http://localhost:8080                  # → Hello from 3f9a1c0b2d7e   (the container ID is the hostname)
docker logs hello                           # see what the app printed
docker exec -it hello sh                    # open a shell INSIDE the container
docker stop hello && docker rm hello        # stop and delete it
```
**Understanding `-p 8080:8000`:** inside the container the app listens on 8000, a port in the container's *private* network namespace. Without `-p`, nothing outside can reach it. `-p 8080:8000` tells Docker: "when traffic hits the host machine on port 8080, forward it to port 8000 inside the container."

**Understanding `ENTRYPOINT` vs `CMD`:** `ENTRYPOINT` is "the program," `CMD` is "its default arguments." `docker run image extra args` replaces `CMD`. In Kubernetes the equivalents are: `command` (replaces ENTRYPOINT) and `args` (replaces CMD).

**Understanding build cache and layer order:** Docker re-runs a step only if that step or anything above it changed. So put things that change **rarely** (installing dependencies) first, and things that change **often** (your source code) last. Otherwise every code edit reinstalls all dependencies and builds take minutes.

**Watch out:** the "latest" tag is not magic; containers lose their data when removed (use volumes); and never put passwords in the Dockerfile (they are baked into image layers forever).


## Concepts
| Term | Meaning |
|---|---|
| Image | Immutable template (layers + metadata) |
| Container | Running (or stopped) instance of an image |
| Dockerfile | Recipe to build an image |
| Registry | Image store (Docker Hub, ECR, GCR/Artifact Registry, ACR, Harbor, Quay) |
| Volume | Persistent storage outside container's writable layer |
| Network | Virtual network connecting containers |

## Dockerfile: annotated, production-grade multi-stage example
```dockerfile
# syntax=docker/dockerfile:1
############ Stage 1: build ############
FROM golang:1.23 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download                  # cached unless deps change (layer ordering!)
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o /out/app ./cmd/app

############ Stage 2: runtime ############
FROM gcr.io/distroless/static-debian12:nonroot     # no shell, no package manager, non-root
COPY --from=build /out/app /app
USER nonroot:nonroot
EXPOSE 8080                          # documentation only; does NOT publish the port
ENTRYPOINT ["/app"]                  # exec form → app is PID 1 and receives SIGTERM directly
CMD ["--port=8080"]                  # default args, overridable
```
Key rules:
- **Order layers by change frequency** (deps before source) to maximize cache hits.
- **Exec form** `["app","arg"]` not shell form `app arg` (shell form wraps in `/bin/sh -c`, so SIGTERM goes to the shell, not your app → 30 s slow shutdown then SIGKILL).
- `ENTRYPOINT` = the executable; `CMD` = default args. In Kubernetes: `command` overrides ENTRYPOINT, `args` overrides CMD.
- Use `.dockerignore`. Pin base image versions/digests. Run as non-root. Scan images (Trivy, Grype). Prefer minimal bases (distroless, alpine (musl caveats), scratch).
- PID 1 in a container does not get default signal handlers and must reap zombies; use `tini`/`--init` or `shareProcessNamespace`/ ensure your app handles SIGTERM.

## Core Docker commands
```bash
docker build -t myapp:1.0 .                    # build
docker run -d --name web -p 8080:80 nginx      # host:container port publish
docker run --rm -it ubuntu bash                # interactive, auto-remove
docker run -m 256m --cpus 0.5 myapp            # memory + CPU limits (cgroups)
docker ps -a ; docker logs -f web ; docker exec -it web sh
docker inspect web                             # full JSON (IP, mounts, cgroup, PID)
docker stats                                   # live cgroup usage
docker images ; docker pull ; docker push ; docker tag
docker history myapp:1.0                       # see layers
docker system df ; docker system prune -a      # disk cleanup
docker volume create data ; docker run -v data:/var/lib/x ...
docker network ls ; docker network inspect bridge
```

## Docker's default networking (precursor to K8s networking, learn this!)

**Understanding this (plain English):** When Docker starts, it creates a **virtual switch** on the machine called `docker0` (a *bridge*). Each container gets a **virtual network cable (a veth pair)**: one end inside the container (appearing as `eth0`), the other end plugged into the bridge. Containers on the same machine can therefore talk to each other through the switch, exactly like computers plugged into the same office switch.

To reach the internet, traffic leaves through the host's real network card. Because containers have *private* IPs, the host **rewrites the source address** (NAT/masquerade) so replies find their way back, and for incoming traffic published with `-p`, the host rewrites the *destination* (DNAT) to the container's private IP.

**Why learn this?** Kubernetes networking solves the *same* problems, but across **many machines**: "how does a container on machine 1 reach a container on machine 2 without NAT?" Docker's simple bridge cannot do that, so Kubernetes adds CNI plugins (Part 8).


**Diagram: Docker bridge networking**

```mermaid
flowchart LR
  subgraph HOST["Docker host"]
    ETH["eth0 192.168.1.10"]
    BR["docker0 bridge 172.17.0.1"]
    subgraph A["netns A"]
      AE["eth0 172.17.0.2"]
    end
    subgraph B["netns B"]
      BE["eth0 172.17.0.3"]
    end
    AE ---|"veth pair"| BR
    BE ---|"veth pair"| BR
    BR -->|"iptables MASQUERADE"| ETH
  end
  ETH --> NET["Internet"]
```

```
 Host
 ┌──────────────────────────────────────────────────────────────────┐
 │  eth0 192.168.1.10  ──► (NAT/MASQUERADE via iptables) ◄─────┐    │
 │                                                              │    │
 │  docker0 (Linux bridge) 172.17.0.1/16                        │    │
 │     │                │                                       │    │
 │  veth1a ─────┐    veth2a ─────┐                              │    │
 │  ┌───────────┼──┐ ┌───────────┼──┐                            │    │
 │  │ netns A   │  │ │ netns B   │  │                            │    │
 │  │  eth0 (veth1b)│ │  eth0 (veth2b)                          │    │
 │  │ 172.17.0.2│  │ │ 172.17.0.3│  │                            │    │
 │  └──────────────┘ └──────────────┘                           │    │
 └──────────────────────────────────────────────────────────────────┘
 • veth pair = virtual Ethernet cable; one end in container netns, the other on the bridge
 • container↔container same host: via bridge (L2 switch)
 • container→internet: default route → docker0 → iptables MASQUERADE (SNAT) → eth0
 • internet→container: `-p 8080:80` creates an iptables DNAT rule host:8080 → 172.17.0.2:80
 • Container IPs are NOT routable across hosts. K8s needs something stronger (Part 8).
```

---

[← Previous: 1.5 Container runtime stack (what actually runs a container)](../01_foundations/05_container_runtime_stack_what_actually_runs_a.md) | [Index](../README.md) | [Next: 1.7 Hand-build a "container" (understand there is no magic) →](../01_foundations/07_hand_build_a_container_understand_there_is_no.md)
