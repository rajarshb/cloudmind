[← Back to index](../README.md)

# 14.4 Debug toolbox image & commands
```bash
kubectl run netshoot --rm -it --image=nicolaka/netshoot -- bash
curl -v http://svc.ns.svc.cluster.local:80 ; dig +short svc.ns ; mtr -rwc 10 10.x.x.x ; iperf3 -c ... ; ss -tulpn ; tcpdump -ni eth0 port 53
openssl s_client -connect host:443 -servername host </dev/null | openssl x509 -noout -dates -subject
```

---

[← Previous: 14.3 Important numbers](../14_cheat_sheets/03_important_numbers.md) | [Index](../README.md) | [Next: 14.5 Certification & learning path →](../14_cheat_sheets/05_certification_and_learning_path.md)
