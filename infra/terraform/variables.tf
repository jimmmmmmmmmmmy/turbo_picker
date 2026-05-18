variable "aws_region" {
  description = "AWS region for the EC2 deployment."
  type        = string
  default     = "us-east-1"
}

variable "instance_type" {
  description = "EC2 instance type for the serving app."
  type        = string
  default     = "t3.micro"
}

variable "key_name" {
  description = "Optional EC2 key pair name for SSH access."
  type        = string
  default     = null
}

variable "repo_url" {
  description = "GitHub repository cloned by cloud-init."
  type        = string
  default     = "https://github.com/jimmmmmmmmmmmy/turbo_picker.git"
}

variable "app_cidr_blocks" {
  description = "CIDR blocks allowed to reach the FastAPI app on port 8000."
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "ssh_cidr_blocks" {
  description = "CIDR blocks allowed to reach SSH. Empty by default."
  type        = list(string)
  default     = []
}
