[← Back to index](../README.md)

# 8.6 Inspecting pod networking on a real node (hands-on)

**Why do this?** Reading about veth pairs is one thing; *finding* one is what makes the concept stick. In the commands below you (1) find the Pod's sandbox, (2) get the PID of its pause process, (3) use `nsenter` to *enter that process's network namespace* and run `ip addr` as if you were inside the Pod, then (4) match the `eth0@ifNN` index to the host-side veth. In an interview, being able to describe this procedure proves you really understand it.

```bash
# On the node (or kubectl debug node/<n> -it --image=nicolaka/netshoot, then chroot /host)
crictl pods --name mypod                      # get pod sandbox ID
crictl inspectp <sandbox-id> | jq '.info.pid, .status.network'   # PID of pause container
PID=$(crictl inspectp <id> | jq -r .info.pid)
nsenter -t $PID -n ip addr                    # → eth0@if23 (the "if23" = peer interface index on host!)
nsenter -t $PID -n ip route                   # default route
nsenter -t $PID -n ss -tulpn                  # listening sockets in the pod
ip link | grep '^23:'                         # host side veth that matches ifindex 23
ip route | grep 10.244.1.2                    # routed CNI: /32 per pod
bridge fdb show ; bridge link                 # bridge CNIs
ip -d link show flannel.1                     # VXLAN VTEP details (vni, dstport)
iptables-save -t nat | less ; nft list ruleset
conntrack -L | grep 10.244.1.2 ; conntrack -S # insert_failed counters!
tcpdump -ni any host 10.244.1.2               # capture on node; or inside pod ns: nsenter -t $PID -n tcpdump -ni eth0
tcpdump -ni eth0 udp port 8472                # see VXLAN encapsulated traffic
```

## Rebuild pod networking by hand (bridge CNI in 12 commands)

**What this script does, in plain words:** it plays the role of the CNI plug-in. It creates two network namespaces (pretend Pods), a bridge (pretend `cni0`), and connects each namespace with a veth pair to the bridge. It assigns IPs from one subnet and shows that they can ping each other. Finally it enables IP forwarding and masquerade so a "Pod" can reach the internet. If you can do this from memory, you understand the CNI.

```bash
ip netns add podA ; ip netns add podB
ip link add br0 type bridge ; ip addr add 10.10.0.1/24 dev br0 ; ip link set br0 up
for p in A B; do
  ip link add veth$p type veth peer name eth0-$p            # create veth pair
  ip link set eth0-$p netns pod$p                           # move one end into the netns
  ip netns exec pod$p ip link set eth0-$p name eth0
  ip link set veth$p master br0 ; ip link set veth$p up     # plug host end into bridge
done
ip netns exec podA ip addr add 10.10.0.2/24 dev eth0 ; ip netns exec podA ip link set eth0 up ; ip netns exec podA ip link set lo up
ip netns exec podB ip addr add 10.10.0.3/24 dev eth0 ; ip netns exec podB ip link set eth0 up ; ip netns exec podB ip link set lo up
ip netns exec podA ping -c1 10.10.0.3                       # works via bridge
# Internet access: default route + masquerade
ip netns exec podA ip route add default via 10.10.0.1
sysctl -w net.ipv4.ip_forward=1
iptables -t nat -A POSTROUTING -s 10.10.0.0/24 ! -o br0 -j MASQUERADE
```
This is **exactly** what the `bridge` + `host-local` CNI plugins do per pod.

---

[← Previous: 8.5 Pod-to-Pod across DIFFERENT nodes: three families](../08_networking/05_pod_to_pod_across_different_nodes_three_families.md) | [Index](../README.md) | [Next: 8.7 Pod → outside the cluster (egress) →](../08_networking/07_pod_outside_the_cluster_egress.md)
