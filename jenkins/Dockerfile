# Local Jenkins with Python 3.11 and the Allure CLI, configured as code.
FROM jenkins/jenkins:2.580.3-lts-jdk21

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends make git curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Python 3.11, to match requirements.txt, whatever the base image ships.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN uv python install 3.11 \
 && ln -s "$(uv python find 3.11)" /usr/local/bin/python3.11

# Allure command line, used by the Allure plugin to build the report.
ARG ALLURE_VERSION=2.46.2
RUN curl -fsSL "https://github.com/allure-framework/allure2/releases/download/${ALLURE_VERSION}/allure-${ALLURE_VERSION}.tgz" \
    | tar -xz -C /opt \
 && ln -s "/opt/allure-${ALLURE_VERSION}" /opt/allure
ENV ALLURE_HOME=/opt/allure

# The repository is mounted read-only from the host with a different owner.
RUN git config --system --add safe.directory '*'

USER jenkins
COPY plugins.txt /usr/share/jenkins/ref/plugins.txt
RUN jenkins-plugin-cli --plugin-file /usr/share/jenkins/ref/plugins.txt
COPY casc.yaml /usr/share/jenkins/ref/casc.yaml

ENV CASC_JENKINS_CONFIG=/usr/share/jenkins/ref/casc.yaml
# No setup wizard. Allow cloning the mounted repo through a file:// URL (local use only).
ENV JAVA_OPTS="-Djenkins.install.runSetupWizard=false -Dhudson.plugins.git.GitSCM.ALLOW_LOCAL_CHECKOUT=true"
