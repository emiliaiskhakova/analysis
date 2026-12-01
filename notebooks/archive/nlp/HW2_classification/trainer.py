import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.notebook import tqdm
from IPython.display import clear_output

plt.rcParams.update({'font.size': 16})
sns.set_style('whitegrid')


def plot_losses(train_losses, train_metrics, val_losses, val_metrics):
    clear_output()
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    axs[0].plot(range(1, len(train_losses) + 1), train_losses, label='train')
    axs[0].plot(range(1, len(val_losses) + 1), val_losses, label='val')
    axs[1].plot(range(1, len(train_metrics) + 1), train_metrics, label='train')
    axs[1].plot(range(1, len(val_metrics) + 1), val_metrics, label='val')

    for ax in axs:
        ax.set_xlabel('epoch')
        ax.legend()

    axs[0].set_ylabel('loss')
    axs[1].set_ylabel('accuracy')
    plt.show()


def train_and_validate(model, optimizer, criterion, metric, train_loader, val_loader,
                       num_epochs, device, train_len, val_len, verbose=True):
    train_losses, val_losses = [], []
    train_metrics, val_metrics = [], []
    model = model.to(device)
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss, running_metric = 0, 0
        pbar = tqdm(train_loader, desc=f'Training {epoch}/{num_epochs}') \
            if verbose else train_loader

        for X_batch, y_batch in pbar:
            X_batch = X_batch.to(device)
            y_batch = y_batch.view(-1)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()

            metric_value = metric(predictions, y_batch)
            running_loss += loss.item() * X_batch.shape[0]
            running_metric += metric_value.item() * X_batch.shape[0]
            if verbose:
                pbar.set_postfix({'loss': loss.item(), 'Accuracy': metric_value.item()})

        train_losses += [running_loss / len(train_len)]
        train_metrics += [running_metric / len(train_len)]

        model.eval()
        running_loss, running_metric = 0, 0
        pbar = tqdm(val_loader, desc=f'Validating {epoch}/{num_epochs}') \
            if verbose else val_loader

        for X_batch, y_batch in pbar:
            X_batch = X_batch.to(device)
            y_batch = y_batch.view(-1)
            y_batch = y_batch.to(device)
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            metric_value = metric(predictions, y_batch)
            running_loss += loss.item() * X_batch.shape[0]
            running_metric += metric_value.item() * X_batch.shape[0]
            if verbose:
                pbar.set_postfix({'loss': loss.item(), 'accuracy': metric_value.item()})

        val_losses += [running_loss / len(val_len)]
        val_metrics += [running_metric / len(val_len)]

        if verbose:
            plot_losses(train_losses, train_metrics, val_losses, val_metrics)

    if verbose:
        print(f'Validation accuracy: {val_metrics[-1]:.3f}')

    return train_metrics[-1], val_metrics[-1]
