#!/usr/bin/env bash
# Run the Jenkins from jenkins/Dockerfile without Docker, on localhost only.
# Needs java 21, python3.11, make, git and curl.
#
#   JENKINS_ADMIN_PASSWORD=... JENKINS_APPROVER_PASSWORD=... jenkins/run-local.sh start
#   jenkins/run-local.sh stop
#   jenkins/run-local.sh snapshot   # copy the working tree into the repo Jenkins builds
set -euo pipefail

JENKINS_VERSION=2.580.3
PLUGIN_MANAGER_VERSION=2.16.0
ALLURE_VERSION=2.46.2

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BASE="${MAMMO_JENKINS_DIR:-$HOME/.mammogram-ml-jenkins}"
export JENKINS_HOME="$BASE/home"
PID_FILE="$BASE/jenkins.pid"
LOG_FILE="$BASE/jenkins.log"

download() {   # url, destination
  [ -f "$2" ] || { echo "Downloading $1"; curl -fsSL -o "$2.part" "$1" && mv "$2.part" "$2"; }
}

start() {
  : "${JENKINS_ADMIN_PASSWORD:?set JENKINS_ADMIN_PASSWORD}"
  : "${JENKINS_APPROVER_PASSWORD:?set JENKINS_APPROVER_PASSWORD}"
  mkdir -p "$BASE" "$JENKINS_HOME/plugins"

  download "https://get.jenkins.io/war-stable/${JENKINS_VERSION}/jenkins.war" "$BASE/jenkins.war"
  download "https://github.com/jenkinsci/plugin-installation-manager-tool/releases/download/${PLUGIN_MANAGER_VERSION}/jenkins-plugin-manager-${PLUGIN_MANAGER_VERSION}.jar" \
           "$BASE/plugin-manager.jar"
  if [ ! -d "$BASE/allure-${ALLURE_VERSION}" ]; then
    download "https://github.com/allure-framework/allure2/releases/download/${ALLURE_VERSION}/allure-${ALLURE_VERSION}.tgz" \
             "$BASE/allure.tgz"
    tar -xzf "$BASE/allure.tgz" -C "$BASE"
  fi

  java -jar "$BASE/plugin-manager.jar" --war "$BASE/jenkins.war" \
       --plugin-file "$REPO_DIR/jenkins/plugins.txt" --plugin-download-directory "$JENKINS_HOME/plugins" >/dev/null

  export CASC_JENKINS_CONFIG="$REPO_DIR/jenkins/casc.yaml"
  export ALLURE_HOME="$BASE/allure-${ALLURE_VERSION}"
  if [ -d "$BASE/snapshot/.git" ]; then
    export REPO_URL="file://$BASE/snapshot"
  else
    export REPO_URL="file://$REPO_DIR"
  fi
  echo "Jenkins will build: $REPO_URL"
  export PATH="$ALLURE_HOME/bin:$PATH"

  nohup java -Djenkins.install.runSetupWizard=false \
             -Dhudson.plugins.git.GitSCM.ALLOW_LOCAL_CHECKOUT=true \
             -jar "$BASE/jenkins.war" --httpListenAddress=127.0.0.1 --httpPort=8080 \
             >"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
  echo "Jenkins starting at http://localhost:8080 (log: $LOG_FILE)"
}

stop() {
  if [ -f "$PID_FILE" ] && kill "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "Jenkins stopped"
  else
    echo "Jenkins was not running"
  fi
  rm -f "$PID_FILE"
}

snapshot() {
  # Commit a copy of the working tree in $BASE/snapshot. This repo is not changed.
  local snap="$BASE/snapshot"
  mkdir -p "$snap"
  rsync -a --delete --exclude .git --exclude .venv --exclude reports --exclude 'data/raw' \
        --exclude .pytest_cache --exclude __pycache__ "$REPO_DIR/" "$snap/"
  cd "$snap"
  [ -d .git ] || git init -q -b main
  git add -A
  git -c user.name="local-ci" -c user.email="local-ci@localhost" \
      commit -q --allow-empty -m "Snapshot $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "Snapshot committed in $snap"
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  snapshot) snapshot ;;
  *) echo "Usage: $0 start|stop|snapshot"; exit 1 ;;
esac
