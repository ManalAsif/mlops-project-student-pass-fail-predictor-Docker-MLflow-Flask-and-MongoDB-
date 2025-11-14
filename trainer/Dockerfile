FROM python:3.10
WORKDIR /trainer

COPY train_model.py .
COPY student_data.csv .

RUN pip install pandas scikit-learn mlflow==2.14

CMD ["python", "train_model.py"]
