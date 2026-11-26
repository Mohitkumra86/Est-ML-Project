import json

with open('notebooks/AQI_Forecasting.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# 1. Update Cell 56: Force fresh training of lstm_residual_model.pt (remove os.path.exists loading branch)
cell_56_new = """# ── Section 23: Train Final Regularized LSTM Residual Model (L = 14) ────────
L_SELECTED = 14

X_tr_seq, y_tr_seq, tr_dates = create_sequences(X_tr_scaled, y_tr_scaled, df_lstm_train['Date'].values, L_SELECTED)
X_v_seq, y_v_seq, v_dates = create_sequences(X_val_scaled, y_val_scaled, df_lstm_val['Date'].values, L_SELECTED)

y_tr_tensor = torch.from_numpy(y_tr_seq).unsqueeze(1)
y_v_tensor = torch.from_numpy(y_v_seq).unsqueeze(1)
assert X_tr_seq.shape[0] == y_tr_tensor.shape[0], 'Residual train sequence/target count mismatch!'
assert y_tr_tensor.ndim == 2 and y_tr_tensor.shape[1] == 1, f'Expected (N, 1), got {y_tr_tensor.shape}'
assert y_v_tensor.ndim == 2 and y_v_tensor.shape[1] == 1, f'Expected (N, 1), got {y_v_tensor.shape}'

train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_seq), y_tr_tensor), batch_size=32, shuffle=True)

torch.manual_seed(42)
np.random.seed(42)
final_lstm_model = LSTMResidualModel(input_dim=len(FINAL_15_FEATURES), hidden_dim=32, dropout=0.2)
criterion = nn.HuberLoss(delta=1.0)
optimizer = torch.optim.Adam(final_lstm_model.parameters(), lr=0.005, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

model_path = f'{MODEL_DIR}/lstm_residual_model.pt'
history = {'train_loss': [], 'val_loss': [], 'lr': []}
best_val_loss = float('inf')
best_weights = None
patience = 12
patience_counter = 0
best_epoch = 0

print(f'Training Final Regularized LSTM Residual Model (Fresh Run)...')
print(f'  Train X shape: {X_tr_seq.shape}, Train y shape: {y_tr_tensor.shape}')
print(f'  Val   X shape: {X_v_seq.shape}, Val   y shape: {y_v_tensor.shape}')

for epoch in range(1, 101):
    final_lstm_model.train()
    batch_losses = []
    for bx, by in train_loader:
        optimizer.zero_grad()
        pred = final_lstm_model(bx)
        assert pred.shape == by.shape, f'Shape mismatch: pred {pred.shape} vs target {by.shape}'
        loss = criterion(pred, by)
        loss.backward()
        nn.utils.clip_grad_norm_(final_lstm_model.parameters(), 1.0)
        optimizer.step()
        batch_losses.append(loss.item())

    avg_train_loss = np.mean(batch_losses)

    final_lstm_model.eval()
    with torch.no_grad():
        v_pred = final_lstm_model(torch.from_numpy(X_v_seq))
        assert v_pred.shape == y_v_tensor.shape, f'Val shape mismatch: pred {v_pred.shape} vs target {y_v_tensor.shape}'
        v_loss = criterion(v_pred, y_v_tensor).item()

    current_lr = optimizer.param_groups[0]['lr']
    history['train_loss'].append(avg_train_loss)
    history['val_loss'].append(v_loss)
    history['lr'].append(current_lr)

    scheduler.step(v_loss)

    if v_loss < best_val_loss:
        best_val_loss = v_loss
        best_weights = {k: v.clone() for k, v in final_lstm_model.state_dict().items()}
        best_epoch = epoch
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f'Early stopping triggered at epoch {epoch}. Best epoch was {best_epoch} with val_loss = {best_val_loss:.4f}')
            break

final_lstm_model.load_state_dict(best_weights)
torch.save({
    'model_state_dict': final_lstm_model.state_dict(),
    'model_config': {'input_dim': 15, 'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.2, 'sequence_length': L_SELECTED},
    'best_epoch': best_epoch,
    'best_val_loss': best_val_loss
}, model_path)

with open(f'{MODEL_DIR}/lstm_training_history.json', 'w') as f:
    json.dump({
        'train_loss': history['train_loss'],
        'val_loss': history['val_loss'],
        'lr': history['lr'],
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'sequence_length': L_SELECTED
    }, f, indent=2)

print(f'Final LSTM model saved to: {MODEL_DIR}/lstm_residual_model.pt')
print(f'Training history saved to: {MODEL_DIR}/lstm_training_history.json')

# ── VISUALIZATION 22: Training History Curves ───────────────────────────────
fig, ax1 = plt.subplots(figsize=(10, 5))
epochs_range = range(1, len(history['train_loss']) + 1)
ax1.plot(epochs_range, history['train_loss'], label='Training Loss (Huber)', color='#2980b9', lw=2)
ax1.plot(epochs_range, history['val_loss'], label='Validation Loss (Huber)', color='#e74c3c', lw=2)
ax1.axvline(best_epoch, color='#27ae60', linestyle='--', label=f'Best Checkpoint (Epoch {best_epoch})')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Huber Loss (Scaled Space)', fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.5)

ax2 = ax1.twinx()
ax2.plot(epochs_range, history['lr'], color='#8e44ad', linestyle=':', label='Learning Rate', alpha=0.7)
ax2.set_ylabel('Learning Rate', color='#8e44ad', fontsize=12)
ax2.tick_params(axis='y', labelcolor='#8e44ad')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.title(f'Phase 4: LSTM Residual Model Training History (L={L_SELECTED}, Hidden=32, Dropout=0.2)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/22_lstm_training_history.png', dpi=300)
plt.close()
print(f'Visualization saved: {SAVE_DIR}/22_lstm_training_history.png')
"""

nb['cells'][56]['source'] = [line + '\n' for line in cell_56_new.strip().split('\n')]

# 2. Update Cell 58: Fix hardcoded R2 percentage and plot title
cell_58_src = ''.join(nb['cells'][58]['source'])
cell_58_src = cell_58_src.replace(
    '(47.87% of ARIMA residual variance explained)',
    '({val_r2*100:.2f}% of ARIMA residual variance explained)'
)
cell_58_src = cell_58_src.replace(
    "r'LSTM Residual Modeling Error Distribution ( - \\hat{e}_t$)'",
    "r'LSTM Residual Modeling Error Distribution ($e_t - \\hat{e}_t$)'"
)
nb['cells'][58]['source'] = [line + '\n' for line in cell_58_src.strip().split('\n')]

# 3. Update Cell 61: Fix tensor shape bug, target scaling on valid targets only, and force fresh training
cell_61_new = """# ── Section 26: Hybrid Integration & Standalone LSTM Training ───────────────
# 1. Load freshly trained LSTM residual model and scalers
with open(f'{MODEL_DIR}/lstm_scalers.pkl', 'rb') as f:
    saved_scalers = pickle.load(f)
x_sc_resid = saved_scalers['x_scaler']
y_sc_resid = saved_scalers['y_scaler']

ckpt = torch.load(f'{MODEL_DIR}/lstm_residual_model.pt', map_location='cpu', weights_only=False)
resid_model = LSTMResidualModel(**{k: v for k, v in ckpt['model_config'].items() if k != 'sequence_length'})
resid_model.load_state_dict(ckpt['model_state_dict'])
resid_model.eval()

# 2. Generate Hybrid Predictions (ARIMA + LSTM residual)
def get_hybrid_preds(df, x_sc, y_sc, model, feats, L):
    X_sc = x_sc.transform(df[feats].values)
    y_sc_vals = y_sc.transform(df['ARIMA_Resid'].values.reshape(-1, 1)).ravel()
    X_seq, y_seq, dates = create_sequences(X_sc, y_sc_vals, df['Date'].values, L)
    with torch.no_grad():
        pred_resid = y_sc.inverse_transform(model(torch.from_numpy(X_seq)).numpy()).ravel()
    arima_map = dict(zip(df['Date'].values, df['ARIMA_Pred'].values))
    actual_map = dict(zip(df['Date'].values, df['Target_AQI'].values))
    arima_p = np.array([arima_map[d] for d in dates])
    actual_a = np.array([actual_map[d] for d in dates])
    return pd.DataFrame({'Date': dates, 'Actual_AQI': actual_a, 'ARIMA_Pred': arima_p,
                         'LSTM_Resid_Pred': pred_resid, 'Hybrid_Pred': arima_p + pred_resid})

hybrid_val = get_hybrid_preds(df_lstm_val, x_sc_resid, y_sc_resid, resid_model, FINAL_15_FEATURES, L_SELECTED)
hybrid_test = get_hybrid_preds(df_lstm_test, x_sc_resid, y_sc_resid, resid_model, FINAL_15_FEATURES, L_SELECTED)

print(f'Hybrid Val: {len(hybrid_val)} dates ({hybrid_val["Date"].iloc[0]} to {hybrid_val["Date"].iloc[-1]})')
print(f'Hybrid Test: {len(hybrid_test)} dates ({hybrid_test["Date"].iloc[0]} to {hybrid_test["Date"].iloc[-1]})')

# 3. Train Standalone LSTM (Direct AQI Prediction - Fresh Run with Fixed Target Shapes & Scaler)
standalone_model_path = f'{MODEL_DIR}/lstm_standalone_model.pt'
standalone_scalers_path = f'{MODEL_DIR}/lstm_standalone_scalers.pkl'

print('\\nTraining Standalone LSTM (Direct AQI Prediction - Fresh Run)...')
x_sc_direct = StandardScaler()
y_sc_direct = StandardScaler()

X_tr_d = x_sc_direct.fit_transform(df_lstm_train[FINAL_15_FEATURES].values)

# Fit target scaler ONLY on observed training Target_AQI values; preserve NaNs for missing labels
valid_train_target_mask = df_lstm_train['Target_AQI'].notna().values
y_sc_direct.fit(df_lstm_train.loc[valid_train_target_mask, 'Target_AQI'].values.reshape(-1, 1))

y_tr_d = np.full(len(df_lstm_train), np.nan)
y_tr_d[valid_train_target_mask] = y_sc_direct.transform(
    df_lstm_train.loc[valid_train_target_mask, 'Target_AQI'].values.reshape(-1, 1)
).ravel()

X_tr_sq, y_tr_sq, tr_sa_dates = create_sequences(X_tr_d, y_tr_d, df_lstm_train['Date'].values, L_SELECTED)
y_tr_sq_tensor = torch.from_numpy(y_tr_sq).unsqueeze(1)
assert y_tr_sq_tensor.ndim == 2 and y_tr_sq_tensor.shape[1] == 1, f'Expected (N, 1), got {y_tr_sq_tensor.shape}'
train_dl = DataLoader(TensorDataset(torch.from_numpy(X_tr_sq), y_tr_sq_tensor), batch_size=32, shuffle=True)

X_val_d = x_sc_direct.transform(df_lstm_val[FINAL_15_FEATURES].values)
y_val_d = y_sc_direct.transform(df_lstm_val['Target_AQI'].values.reshape(-1, 1)).ravel()
X_v_sq_temp, y_v_sq_temp, _ = create_sequences(X_val_d, y_val_d, df_lstm_val['Date'].values, L_SELECTED)
y_v_sq_tensor = torch.from_numpy(y_v_sq_temp).unsqueeze(1)
assert y_v_sq_tensor.ndim == 2 and y_v_sq_tensor.shape[1] == 1, f'Expected (N, 1), got {y_v_sq_tensor.shape}'

print(f'  Standalone Train X shape: {X_tr_sq.shape}, Train y shape: {y_tr_sq_tensor.shape}')
print(f'  Standalone Val   X shape: {X_v_sq_temp.shape}, Val   y shape: {y_v_sq_tensor.shape}')

torch.manual_seed(42)
np.random.seed(42)
standalone_model = LSTMResidualModel(input_dim=len(FINAL_15_FEATURES), hidden_dim=32, dropout=0.2)
sa_crit = nn.SmoothL1Loss()
sa_opt = torch.optim.Adam(standalone_model.parameters(), lr=0.005, weight_decay=1e-4)
sa_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(sa_opt, mode='min', factor=0.5, patience=4)

sa_best_loss, sa_best_w, sa_patience_ctr, sa_best_epoch = float('inf'), None, 0, 0
sa_hist = {'train_loss': [], 'val_loss': [], 'lr': []}

for epoch in range(1, 61):
    standalone_model.train()
    bl = []
    for bx, by in train_dl:
        sa_opt.zero_grad()
        pred = standalone_model(bx)
        assert pred.shape == by.shape, f'Train shape mismatch: pred {pred.shape} vs target {by.shape}'
        loss = sa_crit(pred, by)
        loss.backward()
        sa_opt.step()
        bl.append(loss.item())
    standalone_model.eval()
    with torch.no_grad():
        v_pred = standalone_model(torch.from_numpy(X_v_sq_temp))
        assert v_pred.shape == y_v_sq_tensor.shape, f'Val shape mismatch: pred {v_pred.shape} vs target {y_v_sq_tensor.shape}'
        vl = sa_crit(v_pred, y_v_sq_tensor).item()
    sa_hist['train_loss'].append(np.mean(bl))
    sa_hist['val_loss'].append(vl)
    sa_hist['lr'].append(sa_opt.param_groups[0]['lr'])
    sa_sched.step(vl)
    if vl < sa_best_loss:
        sa_best_loss = vl
        sa_best_w = {k: v.clone() for k, v in standalone_model.state_dict().items()}
        sa_best_epoch = epoch
        sa_patience_ctr = 0
    else:
        sa_patience_ctr += 1
        if sa_patience_ctr >= 12:
            print(f'  Early stopping at epoch {epoch}. Best: {sa_best_epoch}, val_loss={sa_best_loss:.4f}')
            break

standalone_model.load_state_dict(sa_best_w)
torch.save({'model_state_dict': standalone_model.state_dict(),
            'model_config': {'input_dim': 15, 'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.2, 'sequence_length': L_SELECTED},
            'best_epoch': sa_best_epoch, 'best_val_loss': sa_best_loss}, standalone_model_path)
with open(standalone_scalers_path, 'wb') as f:
    pickle.dump({'x_scaler': x_sc_direct, 'y_scaler': y_sc_direct, 'feature_names': FINAL_15_FEATURES}, f)
with open(f'{MODEL_DIR}/lstm_standalone_history.json', 'w') as f:
    json.dump({'train_loss': sa_hist['train_loss'], 'val_loss': sa_hist['val_loss'],
               'lr': sa_hist['lr'], 'best_epoch': sa_best_epoch, 'best_val_loss': sa_best_loss}, f, indent=2)

print(f'Saved fresh Standalone LSTM to {standalone_model_path} (Best epoch: {sa_best_epoch})')

# Generate standalone predictions
X_val_d = x_sc_direct.transform(df_lstm_val[FINAL_15_FEATURES].values)
y_val_d = y_sc_direct.transform(df_lstm_val['Target_AQI'].values.reshape(-1, 1)).ravel()
X_test_d = x_sc_direct.transform(df_lstm_test[FINAL_15_FEATURES].values)
y_test_d = y_sc_direct.transform(df_lstm_test['Target_AQI'].values.reshape(-1, 1)).ravel()

X_v_sq, y_v_sq, v_dt = create_sequences(X_val_d, y_val_d, df_lstm_val['Date'].values, L_SELECTED)
X_te_sq, y_te_sq, te_dt = create_sequences(X_test_d, y_test_d, df_lstm_test['Date'].values, L_SELECTED)

standalone_model.eval()
with torch.no_grad():
    val_sa_pred = y_sc_direct.inverse_transform(standalone_model(torch.from_numpy(X_v_sq)).numpy()).ravel()
    test_sa_pred = y_sc_direct.inverse_transform(standalone_model(torch.from_numpy(X_te_sq)).numpy()).ravel()
"""

nb['cells'][61]['source'] = [line + '\n' for line in cell_61_new.strip().split('\n')]

with open('notebooks/AQI_Forecasting.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Cells 56, 58, and 61 updated successfully!')
