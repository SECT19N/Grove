namespace Grove.Generate;

/// <summary>Address lookup in a paged key and value cache.</summary>
public static class PagedKv {
    /// <summary>Finds where a token is stored.</summary>
    /// <param name="pageTable">Physical page of each logical page.</param>
    /// <param name="tokenPosition">Position in the sequence.</param>
    /// <param name="pageSize">Tokens per page.</param>
    /// <returns>The physical page and the slot inside it.</returns>
    public static (int Page, int Slot) Address(int[] pageTable, int tokenPosition, int pageSize)
        => (pageTable[tokenPosition / pageSize], tokenPosition % pageSize);
}
