# run_remote.sh
docker run -d -p 8000:8000 --name medlandmark-api \
  -v "C:/Users/User/OneDrive/Documents/WORK/xrays/medlandmark-api/models:/app/models" \
  medlandmark-api