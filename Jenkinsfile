// Verification and release pipeline. Every stage calls a Makefile target.
// Stages without code are skipped, and the "Pipeline plan" stage says why.

import groovy.transform.Field

// Stage name -> file that must exist for the stage to be implemented.
@Field Map IMPLEMENTED_BY = [
    'Unit verification'      : 'tests/unit',
    'Build features'         : 'src/mammo/dataset.py',
    'Data verification'      : 'tests/data',
    'Train model'            : 'src/mammo/train.py',
    'Performance'            : 'tests/performance',
    'Robustness'             : 'tests/robustness',
    'Regression'             : 'tests/regression',
    'Drift'                  : 'tests/drift',
    'Traceability'           : 'src/mammo/reporting/traceability.py',
    'Archive release evidence': 'src/mammo/reporting/model_card.py',
]

// Lowest test scope in which each stage runs. smoke < regression < full.
@Field Map MIN_SCOPE = [
    'Build features': 'regression', 'Data verification': 'regression', 'Train model': 'regression',
    'Performance': 'regression', 'Robustness': 'regression', 'Regression': 'regression',
    'Drift': 'full',
]
@Field Map SCOPE_RANK = [smoke: 0, regression: 1, full: 2]

def implemented(String stageName) {
    def path = IMPLEMENTED_BY[stageName]
    return path == null || fileExists(path)
}

def inScope(String stageName) {
    def min = MIN_SCOPE[stageName] ?: 'smoke'
    return SCOPE_RANK[params.TEST_SCOPE] >= SCOPE_RANK[min]
}

def shouldRun(String stageName) {
    if (stageName == 'Build features' && params.DATA_SOURCE != 'dmid-images') return false
    return implemented(stageName) && inScope(stageName)
}

def skipReason(String stageName) {
    if (!implemented(stageName)) return "not implemented yet (${IMPLEMENTED_BY[stageName]} missing)"
    if (stageName == 'Archive release evidence' && !params.RELEASE_CANDIDATE) return 'release candidates only'
    if (!inScope(stageName)) return "outside scope '${params.TEST_SCOPE}' (needs '${MIN_SCOPE[stageName]}')"
    if (stageName == 'Build features' && params.DATA_SOURCE != 'dmid-images') return 'uses committed feature table'
    return ''
}

// Run a make target. A failure marks the stage red but the pipeline continues.
def verify(String target) {
    catchError(buildResult: 'FAILURE', stageResult: 'FAILURE') {
        sh "make ${target}"
    }
}

pipeline {
    agent any

    options {
        timestamps()
        timeout(time: 60, unit: 'MINUTES')
        disableConcurrentBuilds()
        buildDiscarder(logRotator(numToKeepStr: '30'))
    }

    parameters {
        choice(name: 'TEST_SCOPE', choices: ['regression', 'smoke', 'full'],
               description: 'smoke: static checks and unit tests. regression: plus data, training and system verification. full: plus drift.')
        choice(name: 'DATA_SOURCE', choices: ['committed-features', 'dmid-images'],
               description: 'committed-features: use data/processed/features.csv from git. dmid-images: rebuild features from the DMID images on the agent.')
        string(name: 'DMID_DIR', defaultValue: '',
               description: 'Folder with the DMID files on the agent. Empty means data/raw in the workspace.')
        booleanParam(name: 'RELEASE_CANDIDATE', defaultValue: false,
                     description: 'Strict gate (no skipped tests), manual approval, archived release evidence.')
    }

    environment {
        PYTHONUNBUFFERED = '1'
        MAMMO_DATA_DIR = "${params.DMID_DIR}"
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
                script {
                    env.GIT_SHA = sh(returnStdout: true, script: 'git rev-parse --short HEAD').trim()
                    currentBuild.description = "${params.TEST_SCOPE} | ${params.DATA_SOURCE} | ${env.GIT_SHA}" +
                                               (params.RELEASE_CANDIDATE ? ' | RELEASE CANDIDATE' : '')
                }
            }
        }

        stage('Pipeline plan') {
            steps {
                script {
                    def lines = IMPLEMENTED_BY.keySet().collect { name ->
                        def why = skipReason(name)
                        '  ' + name.padRight(26) + (why ? "SKIP  ${why}" : 'RUN')
                    }
                    echo "Commit ${env.GIT_SHA}, scope ${params.TEST_SCOPE}, data ${params.DATA_SOURCE}, " +
                         "release candidate ${params.RELEASE_CANDIDATE}\n" + lines.join('\n')
                }
            }
        }

        stage('Setup') {
            steps {
                sh 'make clean setup'
            }
        }

        stage('Static checks') {
            parallel {
                stage('Lint') {
                    steps { sh 'make lint' }
                }
                stage('Config validation') {
                    steps { sh 'make validate-config' }
                }
            }
        }

        stage('Unit verification') {
            when { expression { shouldRun('Unit verification') } }
            steps { verify('test-unit') }
        }

        stage('Build features') {
            when { expression { shouldRun('Build features') } }
            steps { sh 'make features' }
        }

        stage('Data verification') {
            when { expression { shouldRun('Data verification') } }
            steps { verify('test-data') }
        }

        stage('Train model') {
            when { expression { shouldRun('Train model') } }
            steps { sh 'make train' }
        }

        stage('System verification') {
            parallel {
                stage('Performance') {
                    when { expression { shouldRun('Performance') } }
                    steps { verify('test-performance') }
                }
                stage('Robustness') {
                    when { expression { shouldRun('Robustness') } }
                    steps { verify('test-robustness') }
                }
                stage('Regression') {
                    when { expression { shouldRun('Regression') } }
                    steps { verify('test-regression') }
                }
                stage('Drift') {
                    when { expression { shouldRun('Drift') } }
                    steps { verify('test-drift') }
                }
            }
        }

        stage('Quality gate') {
            steps {
                // A failed gate still lets Traceability run. Approval and archiving need a green build.
                catchError(buildResult: 'FAILURE', stageResult: 'FAILURE') {
                    sh "make gate ${params.RELEASE_CANDIDATE ? 'RELEASE=1' : ''}"
                }
            }
        }

        stage('Traceability') {
            when { expression { shouldRun('Traceability') } }
            steps {
                sh 'make traceability'
                archiveArtifacts artifacts: 'docs/*.md', fingerprint: true
            }
        }

        stage('Release approval') {
            when {
                allOf {
                    expression { params.RELEASE_CANDIDATE }
                    expression { currentBuild.currentResult == 'SUCCESS' }
                    expression { implemented('Archive release evidence') }
                }
            }
            steps {
                timeout(time: 2, unit: 'DAYS') {
                    input message: "Approve release evidence for ${env.GIT_SHA}?",
                          ok: 'Approve', submitter: 'qa-release'
                }
            }
        }

        stage('Archive release evidence') {
            when {
                allOf {
                    expression { params.RELEASE_CANDIDATE }
                    expression { currentBuild.currentResult == 'SUCCESS' }
                    expression { implemented('Archive release evidence') }
                }
            }
            steps {
                archiveArtifacts artifacts: 'models/**, reports/metrics.json, reports/quality_gate.json, docs/*.md',
                                 fingerprint: true
            }
        }
    }

    post {
        always {
            junit testResults: 'reports/junit/*.xml', allowEmptyResults: true
            allure results: [[path: 'reports/allure-results']], includeProperties: false
            publishHTML(target: [
                reportName : 'pytest HTML',
                reportDir  : 'reports/html',
                reportFiles: 'unit.html,data.html,performance.html,robustness.html,regression.html,drift.html',
                allowMissing: true, alwaysLinkToLastBuild: true, keepAll: true,
            ])
            archiveArtifacts artifacts: 'reports/**', allowEmptyArchive: true
        }
        failure {
            echo 'Build FAILED. Open the Allure report or the quality gate output for the failing requirement.'
        }
        cleanup {
            cleanWs()
        }
    }
}
