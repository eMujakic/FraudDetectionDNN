import torch
import torch.optim as optim

def train_model(train_loader, model, criterion, optimizer, num_epochs, device, logger):
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        model.train()
        for inputs, labels in train_loader:
            try:
                inputs, labels = inputs.to(device), labels.to(device)  # Move data to the device
                outputs = model(inputs)  # Forward pass
                loss = criterion(outputs.view(-1), labels)  # Compute loss

                optimizer.zero_grad()  # Clear gradients
                loss.backward()  # Backpropagation
                optimizer.step()  # Update weights
                epoch_loss += loss.item()  # Accumulate loss
            except Exception as e:
                logger.error("Error during training iteration: %s", e)
                continue  # Skip this iteration

        avg_loss = epoch_loss / len(train_loader)  # Compute average loss
        logger.info(f'Epoch [{epoch + 1}/{num_epochs}], Avg Loss: {avg_loss:.4f}')
        scheduler.step(avg_loss)

def validation_loop(model, val_loader, criterion):
    model.eval()  # Set model in evaluation mode
    val_loss = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            loss = criterion(outputs.view(-1), labels)
            val_loss += loss.item()  # Accumulate loss
    return val_loss / len(val_loader)