FROM smart_transcribe/base:latest

WORKDIR /smart_transcribe

 # 设置时区为北京时间
ENV TZ=Asia/Shanghai
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

COPY .env ./
COPY .env.test ./
COPY assets/ ./assets/
COPY src/ ./src/

# EXPOSE 32351

# # 默认启动命令（只跑API服务，如果跑worker要在docker-compose里覆盖）
# CMD ["gunicorn", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "src.api:app", "--bind", "0.0.0.0:32351"]
