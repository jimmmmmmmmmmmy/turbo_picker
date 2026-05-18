# Infrastructure

This folder contains the reproducible deployment assets for the public EC2
serving layer.

- `systemd/turbo-meta-picker.service`: systemd unit used by the live instance.
- `scripts/bootstrap_ec2.sh`: Ubuntu bootstrap script for installing Python,
  uv, cloning the repo, syncing dependencies, and installing the service.
- `terraform/`: minimal AWS EC2/security-group definition with user data.

The current live instance is documented in
`project2/infra_notes/ec2_deployment.md`. Secrets, private keys, AWS access keys,
and Databricks tokens are intentionally not included.
