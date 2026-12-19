[← Back to index](../README.md)

# 1.4 Union / overlay filesystems & images

<p align="center">
  <img src="../assets/image_layers.svg" alt="Image layers, copy-on-write and writable container layer" width="900">
</p>
<p align="center"><sub><b>Illustration:</b> Image layers, copy-on-write, and why data must live in volumes</sub></p>


## Understanding images and layers (plain English)

**What is an image?** An **image** is a **read-only package** containing everything a program needs to run: a minimal operating-system file tree (like Debian or Alpine's files, but *not* a kernel), your libraries, your application, and some metadata (which command to run, which environment variables to set). A **container** is a running copy of an image.

> **Analogy: a recipe kit vs the cooked meal.** The *image* is the sealed meal-kit box with all ingredients and instructions. The *container* is the meal you cook from it. You can cook the same kit 100 times; each meal is separate, and eating one does not change the box.

**What are layers?** An image is not one big file. It is a **stack of layers**, each layer recording "these files were added/changed/deleted" by one build step.

> **Analogy: transparent sheets on an overhead projector.** Each sheet adds a bit of drawing; stack them and you see the combined picture. Lower sheets are never modified; you just lay another on top.

**Why layers?** **Sharing and speed.** If 20 images are all built on the same base OS layer, that layer is stored once and downloaded once. If you only change your app code, only the top layer is rebuilt and re-uploaded.

**How does a container write files if the image is read-only?** The runtime adds a thin **writable layer on top** (a *copy-on-write* layer):
- Reading a file: comes from the lowest layer that has it.
- Changing a file from a lower layer: it is **copied up** into the writable layer first, then modified there.
- Deleting a file: a "whiteout" marker hides it.
When the container is deleted, **its writable layer is deleted too**. This is why **data you care about must go into a volume**, never the container's own filesystem.

The Linux feature that merges the layers into one visible tree is **overlayfs** (an "overlay/union filesystem").

**Image names:**
- `nginx:1.27` → repository `nginx`, tag `1.27`. **Tags are labels that can be moved** (someone can push a different image under `nginx:1.27` tomorrow). `latest` is just a tag, not "the newest."
- `nginx@sha256:ab12...` → **digest**, a fingerprint of the exact content. **Immutable.** Pin production deployments by digest for reproducibility and security.
- A **registry** is the server storing images (Docker Hub, AWS ECR, Google Artifact Registry, Azure ACR, Harbor, Quay). `docker pull` downloads; `docker push` uploads.


**Diagram: Image layers to container rootfs**

```mermaid
flowchart TB
  subgraph IMG["Image: read-only, content-addressed layers"]
    L1["Layer 1: base OS"] --> L2["Layer 2: config"] --> L3["Layer 3: packages"] --> L4["Layer 4: app"]
  end
  L4 --> OV["overlayfs merged view"]
  UP["Writable upperdir: copy-on-write, destroyed with container"] --> OV
  OV --> CT["Container rootfs"]
  CT -.->|"persistent data"| VOL["Volume"]
```


A **container image** = ordered stack of **read-only layers** (tarballs of filesystem diffs) + **config JSON** (env, entrypoint, cmd, user, exposed ports) + **manifest** (lists layer digests). Standardized by the **OCI Image Spec**.

```
 Image (read-only layers)                 Running container
 ┌───────────────────────────┐            ┌───────────────────────────┐
 │ Layer 4: COPY app.jar     │  ◄─ lower  │ Writable layer (upperdir) │ ← copy-on-write
 ├───────────────────────────┤            ├───────────────────────────┤
 │ Layer 3: RUN apt install  │            │ Layer 4..1 (lowerdirs)    │
 ├───────────────────────────┤            └───────────────────────────┘
 │ Layer 2: /etc config      │            Merged view mounted by overlayfs:
 ├───────────────────────────┤            mount -t overlay overlay \
 │ Layer 1: base OS (debian) │              -o lowerdir=L4:L3:L2:L1,upperdir=U,workdir=W /merged
 └───────────────────────────┘
 Layers are content-addressed (sha256) → shared between images and cached.
```
- **Copy-on-write**: modifying a file from a lower layer copies it up to the writable layer first. Deleting creates a "whiteout" marker. Writable layer is **destroyed with the container** → data must go to **volumes**.
- Image identified by: `registry/repo:tag` (mutable!) or `repo@sha256:digest` (immutable). **In production, pin by digest.**

---

[← Previous: 1.3 cgroups (what a process can USE)](../01_foundations/03_cgroups_what_a_process_can_use.md) | [Index](../README.md) | [Next: 1.5 Container runtime stack (what actually runs a container) →](../01_foundations/05_container_runtime_stack_what_actually_runs_a.md)
