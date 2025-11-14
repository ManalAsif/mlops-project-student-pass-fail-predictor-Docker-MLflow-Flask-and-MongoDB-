FROM python:3.10
WORKDIR /mlflow

RUN pip install mlflow==2.14 psycopg2-binary boto3

EXPOSE 5000

COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

CMD ["./entrypoint.sh"]
