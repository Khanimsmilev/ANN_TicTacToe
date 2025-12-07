import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random


def check_winner(board):
    board = np.array(board)
    n = board.shape[0]

    for i in range(n):
        if np.all(board[i] == 1): return 0
        if np.all(board[i] == -1): return 1
        if np.all(board[:, i] == 1): return 0
        if np.all(board[:, i] == -1): return 1

    if np.all(np.diag(board) == 1): return 0
    if np.all(np.diag(board) == -1): return 1
    if np.all(np.diag(np.fliplr(board)) == 1): return 0
    if np.all(np.diag(np.fliplr(board)) == -1): return 1

    return 2


def gen_x_win(n=3):
    board = np.zeros((n, n), dtype=int)

    w = random.choice(["row", "col", "diag", "anti"])
    idx = random.randint(0, n - 1)

    if w == "row":
        board[idx, :] = 1
    elif w == "col":
        board[:, idx] = 1
    elif w == "diag":
        np.fill_diagonal(board, 1)
    else:
        np.fill_diagonal(np.fliplr(board), 1)

    for i in range(n):
        for j in range(n):
            if board[i, j] == 0:
                board[i, j] = random.choice([-1, 0, 1])

    return board


def gen_o_win(n=3):
    board = np.zeros((n, n), dtype=int)

    w = random.choice(["row", "col", "diag", "anti"])
    idx = random.randint(0, n - 1)

    if w == "row":
        board[idx, :] = -1
    elif w == "col":
        board[:, idx] = -1
    elif w == "diag":
        np.fill_diagonal(board, -1)
    else:
        np.fill_diagonal(np.fliplr(board), -1)

    for i in range(n):
        for j in range(n):
            if board[i, j] == 0:
                board[i, j] = random.choice([-1, 0, 1])

    return board


def gen_no_win(n=3):
    while True:
        board = np.random.choice([-1, 0, 1], size=(n, n))
        if check_winner(board) == 2:
            return board


def generate_dataset(samples=30000, n=3):
    X, y = [], []
    each = samples // 3

    for _ in range(each):
        b = gen_x_win(n)
        X.append(b.flatten())
        y.append(0)

    for _ in range(each):
        b = gen_o_win(n)
        X.append(b.flatten())
        y.append(1)

    for _ in range(each):
        b = gen_no_win(n)
        X.append(b.flatten())
        y.append(2)

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    return X, y


class TicTacToeANN(nn.Module):
    def __init__(self, n):
        super().__init__()
        input_size = n * n
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 3)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def train_model(n=3, epochs=25):
    X, y = generate_dataset(30000, n)

    X = torch.tensor(X)
    y = torch.tensor(y)

    model = TicTacToeANN(n)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch + 1}, Loss = {loss.item():.4f}")

    return model


def predict_winner(model, board):
    board = torch.tensor(np.array(board).flatten(), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = model(board)
        pred = torch.argmax(logits, dim=1).item()

    return ["X won", "O won", "No Winner"][pred]


model = train_model(n=3, epochs=20)

board1 = [
    [-1, -1, -1],
    [1, 0, 0],
    [0, 1, 0]
]

print("Result:", predict_winner(model, board1))
