# Stage-0 test fixtures

| File | What | Source |
|---|---|---|
| `xml-core-0.19build1/catalog.header`, `catalog.footer` | xml-core 0.19build1's `/usr/share/xml-core/catalog.{header,footer}`, byte for byte | Ubuntu 26.04 (`xml-core 0.19build1`, the build snapshot's version) |
| `xml-core-0.19build1/etc-xml-catalog.ubuntu-26.04`, `etc-xml-catalog.old.ubuntu-26.04`, `var-lib-xml-core-catalog.ubuntu-26.04` | an Ubuntu 26.04 root's `/etc/xml/catalog`, `catalog.old` and `/var/lib/xml-core/catalog` (6/5/6 entries: xml-core's and polkitd's) | the same release |
| `xml-core-0.19build1/var-lib-xml-core-catalog.ext-ovms07-2a` | a stage-0 build guest's `/var/lib/xml-core/catalog` (543 B, four lines, not in sorted order) | read with `guestfish --ro` from a build disk; the file name ends in the recorded capture name |
