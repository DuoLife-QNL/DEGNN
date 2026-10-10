python chunkgnn_opt/main.py \
    dataset=Amazon model=SAGE \
    training_settings.evaluate=False \
    training_settings=super_batch \
    model.params.architecture.num_layers=3 \
    model.params.architecture.hidden_channels=256 \
    model.params.architecture.dropout=0.5 \
    model.params.batch_size=1024 \
    model.params.lr=0.01 \
    model.params.epochs=11
