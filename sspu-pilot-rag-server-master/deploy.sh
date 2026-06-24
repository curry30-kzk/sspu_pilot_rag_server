#!/bin/bash

# 设置远程服务器信息
REMOTE_HOST="10.100.1.120"
REMOTE_USER="sspu-pub"
REMOTE_PASS="sspu106106"
REMOTE_PATH="/home/sspu-pub/work/sspu-pilot-rag-server"
OUT_PORT=5000
INNER_PORT=8000

# 打包项目文件（排除不需要的文件）
echo "Packaging project files..."
# 删除已存在的部署包
rm -f deploy.tar.gz
# 修改: tar --exclude='*.pyc' --exclude='__pycache__' --exclude='.git' --exclude='*.log' -czf deploy.tar.gz .
tar --exclude='*.pyc' --exclude='__pycache__' --exclude='.git' --exclude='*.log' --exclude='venv' --exclude='deploy.tar.gz' -czf deploy.tar.gz .

# 通过SSH上传文件到远程服务器
echo "Uploading files to remote server..."
echo "Please enter password for ${REMOTE_USER}@${REMOTE_HOST}:"
scp deploy.tar.gz ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PATH}/

# 在远程服务器上执行部署命令
echo "Deploying on remote server..."
echo "Please enter password for ${REMOTE_USER}@${REMOTE_HOST}:"
ssh ${REMOTE_USER}@${REMOTE_HOST} "
  cd ${REMOTE_PATH} &&
  tar -xzf deploy.tar.gz &&
  rm deploy.tar.gz &&
  echo 'Building Docker image...' &&
  docker build -t sspu-pilot-rag-server . &&
  echo 'Stopping existing container...' &&
  docker stop sspu-pilot-rag-server || true &&
  docker rm sspu-pilot-rag-server || true &&
  echo 'Starting new container...' &&
  docker run -d \
    --restart=always \
    --name sspu-pilot-rag-server \
    -p ${OUT_PORT}:${INNER_PORT} \
    sspu-pilot-rag-server &&
  echo 'Deployment completed! Server is running on port ${OUT_PORT}.'
"

# 清理本地打包文件
rm deploy.tar.gz

echo "Remote deployment finished!"
echo "Tip: To avoid entering passwords repeatedly, consider setting up SSH key-based authentication."