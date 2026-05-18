terraform {
  required_version = ">= 1.6.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"]

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*"]
  }
}

resource "aws_security_group" "turbo_picker" {
  name        = "turbo-meta-picker"
  description = "Public HTTP access for Turbo Meta Picker"

  ingress {
    description = "Turbo Meta Picker HTTP"
    from_port   = 8000
    to_port     = 8000
    protocol    = "tcp"
    cidr_blocks = var.app_cidr_blocks
  }

  dynamic "ingress" {
    for_each = var.ssh_cidr_blocks
    content {
      description = "SSH"
      from_port   = 22
      to_port     = 22
      protocol    = "tcp"
      cidr_blocks = [ingress.value]
    }
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "turbo_picker" {
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = var.instance_type
  key_name               = var.key_name
  vpc_security_group_ids = [aws_security_group.turbo_picker.id]
  user_data              = templatefile("${path.module}/user_data.sh.tpl", {
    repo_url = var.repo_url
  })

  tags = {
    Name    = "turbo-meta-picker"
    Project = "Dota Analytics Project 2"
  }
}
