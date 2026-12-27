# Security policy

## Supported versions

Grove has no releases yet. Security fixes go to the latest code on `master`.

## Reporting a vulnerability

**Please do not describe a vulnerability in a public issue.**

[Report it privately on GitHub](https://github.com/SECT19N/Grove/security/advisories/new). If that page is not available to you, open an issue that says only that you need a private way to report a security problem, without any details.

Helpful to include:

- what an attacker could do
- the affected code and commit
- steps or a small file that shows the problem
- your system and .NET version

Please allow time for a fix before publishing the details. You will be credited if you wish.

## What counts

Examples of security problems:

- a crafted model, image, sound or data file that runs code, reads or writes files it should not, or uses far more memory or time than its size explains
- a way around the checksum of downloaded files
- content from a run that executes as script in an HTML report

Wrong predictions, and models that can be fooled by unusual inputs, are normally not vulnerabilities in Grove. Please report ordinary bugs as issues.

## Using Grove safely

Treat model and data files from strangers as untrusted input. Load them in a process with few rights and with limits on memory and time.
