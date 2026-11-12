"""Market-only Student (docs/student_market_only_contract.md, protocol market_only_position_v1).

    market -> features X          inputs.py
    reference -> labels y         labels.py (+ references.py for the family)
    train(X, y, recipe) -> model  nets.py, train.py
    predict(model, X) -> scores   predict.py
    compare(prediction, ref) -> J evaluate.py
    execute(prediction) -> PnL    evaluate.py

No module of the trainer / predictor receives an Oracle object, its parameters, a teacher account or a teacher mask."""
