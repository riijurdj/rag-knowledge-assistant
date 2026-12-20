# IT Security Policy (SEC-POL-014)

## 1. Scope

This policy (reference **SEC-POL-014**) applies to all employees, contractors, and vendors who access company systems, networks, or data, whether from a company office or remotely.

## 2. Multi-Factor Authentication (MFA)

All employees must enable multi-factor authentication (MFA) on their corporate account within **7 days** of their start date. MFA must use an approved authenticator app; SMS-based codes are not accepted as the primary factor due to SIM-swap risk. Accounts that do not have MFA enabled after the 7-day grace period are automatically locked until MFA is configured, and the employee's manager is notified.

## 3. VPN and Remote Access

Any access to internal systems from outside the office network requires a connection through the company VPN client (GlobalProtect). VPN credentials are provisioned during onboarding and must be configured within the employee's first week. Remote access sessions automatically disconnect after 30 minutes of inactivity and require re-authentication. Split-tunneling is disabled by default; all traffic routes through the corporate network while the VPN is active.

## 4. Passwords

Passwords must be at least 12 characters long and changed every 90 days. Password reuse across the last 10 passwords is blocked by the identity provider. Shared accounts are not permitted under any circumstances.

## 5. Device Security

Company-issued laptops must have full-disk encryption and the endpoint security agent enabled at all times. Personal devices may not be used to access confidential systems or customer data. A lost or stolen device must be reported to IT Security within **2 hours** of discovery so the device can be remotely wiped.

## 6. Security Awareness Training

All employees must complete annual security awareness training. The deadline for the current cycle is **January 31**. Employees who miss the deadline lose access to email and internal systems until the training is completed.

## 7. Software and SaaS Approvals

New software or SaaS subscriptions must be reviewed by IT Security before purchase (see expense code EXP-12 in the expense policy). Unreviewed software may not be installed on company devices.

## 8. Incident Reporting

Suspected security incidents, including phishing emails, must be reported to security@company.internal immediately. Do not forward suspicious attachments; use the "Report Phishing" button in the email client instead.
