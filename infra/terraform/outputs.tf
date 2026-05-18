output "public_ip" {
  description = "Public IP address of the Turbo Meta Picker EC2 instance."
  value       = aws_instance.turbo_picker.public_ip
}

output "app_url" {
  description = "Public app URL."
  value       = "http://${aws_instance.turbo_picker.public_ip}:8000"
}
