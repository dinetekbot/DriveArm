
# DriveArm

## Project objective

DriveArm is a Physical AI prototype in which an SO-101 robotic
arm learns to drive a simulated vehicle by physically operating
its steering wheel and adapting to unfamiliar roads and vehicle
dynamics.

The project is developed for Cyberwave Builders Program Cohort 3.

Submission deadline: December 31, 2026.

## Developer context

The developer has experience with Python, C, C++, ROS2, Gazebo,
URDF and robotic systems, but is a beginner in MuJoCo,
Cyberwave, imitation learning, VLA and world models.

Act as both an engineering assistant and a technical mentor.

## Development environment

- Fedora Linux
- Python 3.11.8
- Intel Core i7-1255U
- 16 GB RAM
- Intel UHD integrated graphics
- No dedicated GPU
- Limited disk space
- VS Code with Codex

Prioritize lightweight, CPU-compatible solutions.

## Technical stack

- Python
- MuJoCo
- MJCF
- Cyberwave Studio and Python SDK
- NumPy
- OpenCV
- PyTorch and LeRobot when needed

Do not install all dependencies in advance.

## Development phases

1. Cyberwave and MuJoCo setup.
2. SO-101 simulation and joint control.
3. Physical steering wheel mechanism.
4. Robotic arm steering control.
5. Vehicle dynamics and camera integration.
6. Conventional autonomous driving baseline.
7. Demonstration dataset generation.
8. Learned visuomotor driving policy.
9. Generalization and adaptation.
10. World model or VLA extensions if feasible.

## Core requirements

- The SO-101 must remain central to the project.
- The arm must physically manipulate the steering wheel.
- Vehicle steering must depend on measured wheel rotation.
- The driving policy must not bypass the robotic arm.
- Initial vehicle speed will be constant.
- Acceleration and braking are optional future extensions.
- Cyberwave must be meaningfully integrated.
- All development and evaluation are simulation-only.

## Cyberwave-first development

Cyberwave is a central component of DriveArm. Meaningful use of its
capabilities is an important competition consideration.

Before implementing a new component:

1. Check official Cyberwave documentation and available assets for
   existing solutions to the component's requirements.
2. Prefer Cyberwave assets, scene generation, simulation, SDK,
   workflows and orchestration when technically appropriate.
3. If a custom or local implementation is needed, explain which
   requirements the available Cyberwave options cannot meet.
4. Document how Cyberwave contributes to project functionality.
   Avoid duplicate work and integrations used only for display or submission.
5. Preserve the Physical AI control path. The policy must drive the
   SO-101 to physically turn the wheel in simulation. Measured wheel
   rotation must determine vehicle steering.

## Engineering rules

- Follow an incremental development approach.
- Do not implement future phases without approval.
- Explain important technical concepts and decisions.
- Verify APIs against official documentation.
- Never invent Cyberwave SDK methods.
- Prefer existing validated open-source resources.
- Keep the architecture simple and modular.
- Avoid unnecessary abstractions and dependencies.
- Test each implementation before proceeding.
- Report errors, limitations and unverified assumptions.
- Never expose credentials or API tokens.
- Do not execute destructive commands without approval.

## Learning approach

Before implementing a major component:

1. Explain its purpose.
2. Explain the relevant technical concepts.
3. Propose a minimal implementation.
4. Implement and test it after approval.
5. Explain the resulting code.

The developer must be able to understand and explain the project.

## Current milestone

Day 1: December 16, 2026.

Configure the development environment, understand Cyberwave,
install MuJoCo, load an SO-101 simulation and control its joints
programmatically using Python.

Do not implement vehicle dynamics or AI training yet.
