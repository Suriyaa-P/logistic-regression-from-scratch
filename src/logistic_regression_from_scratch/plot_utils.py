import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def animate_gradient_descent(cost_history, interval=50, repeat=False):
    epochs = len(cost_history)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.canvas.manager.set_window_title("Gradient Descent Convergence")

    ax.set_xlim(0, epochs)
    ax.set_ylim(0, max(cost_history) * 1.1)
    ax.set_title("Cost Dropping Step by Step")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cost")
    ax.grid(True, linestyle="--", alpha=0.6)

    line, = ax.plot([], [], color="royalblue", linewidth=2)
    dot, = ax.plot([], [], "ro", markersize=8)
    status_text = ax.text(0.65, 0.82, "", transform=ax.transAxes,
                          bbox=dict(facecolor="white", alpha=0.85))

    def update(frame):
        line.set_data(range(frame + 1), cost_history[:frame + 1])
        dot.set_data([frame], [cost_history[frame]])
        status_text.set_text(f"Epoch: {frame}/{epochs - 1}\nCost: {cost_history[frame]:.4f}")
        return line, dot, status_text

    ani = FuncAnimation(fig, update, frames=range(epochs), interval=interval, blit=True, repeat=repeat)
    plt.tight_layout()
    plt.show()
    return ani
