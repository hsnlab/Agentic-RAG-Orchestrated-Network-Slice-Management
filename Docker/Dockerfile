FROM ollama/ollama

EXPOSE 11434

RUN ollama serve & \
    sleep 10 && \
    ollama pull mistral

CMD ["serve"]